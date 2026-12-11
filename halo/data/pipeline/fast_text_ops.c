// ByteLevel BPE and packing operate directly on Arrow buffers.
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { OTHER, LETTER, NUMBER, SPACE };
enum { GPT2, SINGLE_DIGIT, THREE_DIGITS };
enum { FALLBACK = -1, NEEDS_NFC = -2, ADDED_MATCH = -3, OUT_OF_MEMORY = -4 };
enum { UNICODE_SIZE = 0x110000, KIND_MASK = 7, CASE_FOLD = 64, NFC_CHECK = 128 };
enum { ROWS_PER_SLAB = 128, CACHE_SIZE = 1 << 15, SHORT_PIECE = 48, SHORT_TOKEN_SLOTS = 1 << 15 };

typedef uint8_t Byte;
#include "bpe_vocabulary.h"
typedef struct { int rank, token; } Rule;
typedef struct { uint64_t key; Rule rule; } Merge;
typedef struct { const Byte *bytes; int length, next; } AddedToken;

typedef struct {
    uint64_t hash;
    int first;
    uint8_t bytes, count;
} CacheEntry;

typedef struct {
    Byte key[32];
    int rest[7];
} CacheTail;

typedef struct WordCache {
    struct WordCache *next;
    CacheEntry entries[CACHE_SIZE];
    CacheTail tails[CACHE_SIZE];
} WordCache;

typedef struct { uint64_t key; int token; Byte length; } ShortToken;
typedef struct { Byte bytes[32], length; } Spelling;
typedef struct {
    ShortToken *short_tokens;
    Spelling *spellings;
    int *known;
    size_t known_mask;
    pthread_mutex_t cache_lock;
    WordCache *available;
    int caches, cache_limit;
    int alphabet[256], pattern, prefix_space;
    Byte ascii[128], unicode[UNICODE_SIZE];
    Rule byte_pairs[256][256];
    Merge *merges;
    size_t mask;
    int first_added, added_head[256];
    Byte *added_text;
    AddedToken *added;
} Model;

static uint64_t mix(uint64_t value) {
    value ^= value >> 33;
    value *= UINT64_C(0xff51afd7ed558ccd);
    return value ^ (value >> 33);
}

static uint64_t pair_key(int a, int b) {
    return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
}

static size_t merge_slot(const Model *m, uint64_t key) {
    size_t slot = mix(key) & m->mask;
    while (m->merges[slot].rule.rank != INT32_MAX && m->merges[slot].key != key)
        slot = (slot + 1) & m->mask;
    return slot;
}

static Rule lookup(const Model *m, int a, int b) {
    return m->merges[merge_slot(m, pair_key(a, b))].rule;
}

void bpe_free(Model *m) {
    if (!m) return;
    while (m->available) {
        WordCache *next = m->available->next;
        free(m->available);
        m->available = next;
    }
    pthread_mutex_destroy(&m->cache_lock);
    free(m->short_tokens);
    free(m->known);
    free(m->spellings);
    free(m->merges);
    free(m->added_text);
    free(m->added);
    free(m);
}

static int build_known_tokens(Model *m, const int *triples, int count);

void *bpe_create(const int *alphabet, const int *triples, int count, int pattern,
                 const Byte *strings, const int *offsets, int names, int prefix, const Byte *classes) {
    if (count < 0 || names < 0 || pattern < GPT2 || pattern > THREE_DIGITS) return NULL;
    const int *rules = triples;
    Model *m = calloc(1, sizeof(*m));
    if (!m) return NULL;
    if (pthread_mutex_init(&m->cache_lock, NULL)) { free(m); return NULL; }
    m->pattern = pattern;
    m->prefix_space = prefix;
    memcpy(m->alphabet, alphabet, sizeof(m->alphabet));
    memcpy(m->unicode, classes, sizeof(m->unicode));
    for (int i = 0; i < 128; ++i) {
        if ((i | 32) >= 'a' && (i | 32) <= 'z') m->ascii[i] = LETTER;
        else if (i >= '0' && i <= '9') m->ascii[i] = NUMBER;
        else if (i == ' ' || (i >= 9 && i <= 13)) m->ascii[i] = SPACE;
    }
    size_t capacity = 1;
    while (capacity <= (size_t)count * 2) capacity *= 2;
    m->mask = capacity - 1;
    m->merges = malloc(capacity * sizeof(*m->merges));
    if (!m->merges) goto failed;
    for (size_t i = 0; i < capacity; ++i) m->merges[i].rule = (Rule){INT32_MAX, -1};
    for (int i = 0; i < count; ++i, triples += 3) {
        uint64_t key = pair_key(triples[0], triples[1]);
        m->merges[merge_slot(m, key)] = (Merge){key, {i, triples[2]}};
    }
    for (int a = 0; a < 256; ++a)
        for (int b = 0; b < 256; ++b)
            m->byte_pairs[a][b] = lookup(m, alphabet[a], alphabet[b]);
    m->first_added = -1;
    memset(m->added_head, -1, sizeof(m->added_head));
    if (names) {
        m->added = calloc((size_t)names, sizeof(*m->added));
        m->added_text = malloc((size_t)offsets[names]);
        if (!m->added || !m->added_text) goto failed;
        memcpy(m->added_text, strings, (size_t)offsets[names]);
        for (int i = 0; i < names; ++i) {
            const Byte *p = m->added_text + offsets[i];
            int length = offsets[i+1] - offsets[i];
            if (!length) continue;
            m->added[i] = (AddedToken){p, length, m->added_head[*p]};
            m->added_head[*p] = i;
            if (m->first_added == -1) m->first_added = *p;
            else if (m->first_added != *p) m->first_added = -2;
        }
    }
    if (!build_known_tokens(m, rules, count)) goto failed;
    return m;
failed:
    bpe_free(m);
    return NULL;
}

static int contains_added(const Model *m, const Byte *p, const Byte *end) {
    if (m->first_added == -1) return 0;
    while (p < end) {
        if (m->first_added >= 0) {
            p = memchr(p, m->first_added, (size_t)(end - p));
            if (!p) break;
        }
        for (int i = m->added_head[*p]; i >= 0; i = m->added[i].next) {
            AddedToken token = m->added[i];
            if (end - p >= token.length && !memcmp(p, token.bytes, (size_t)token.length)) return 1;
        }
        ++p;
    }
    return 0;
}

static int width(Byte lead) {
    return 1 + (lead >= 0xc0) + (lead >= 0xe0) + (lead >= 0xf0);
}

static uint32_t scalar(const Byte *p, int n) {
    uint32_t value = p[0] & (0x7f >> n);
    for (int i = 1; i < n; ++i) value = (value << 6) | (p[i] & 63);
    return value;
}

#if defined(__AVX2__)
typedef char AsciiBlock __attribute__((vector_size(32)));
static unsigned high_bits(AsciiBlock block) { return (unsigned)__builtin_ia32_pmovmskb256(block); }
#elif defined(__SSE2__)
typedef char AsciiBlock __attribute__((vector_size(16)));
static unsigned high_bits(AsciiBlock block) { return (unsigned)__builtin_ia32_pmovmskb128(block); }
#endif

static int check_text(const Model *m, const Byte *p, const Byte *end, int normalized) {
    while (p < end) {
#if defined(__AVX2__) || defined(__SSE2__)
        if ((size_t)(end-p) >= sizeof(AsciiBlock)) {
            AsciiBlock block;
            memcpy(&block, p, sizeof(block));
            unsigned non_ascii = high_bits(block);
            if (!non_ascii) { p += sizeof(block); continue; }
            p += __builtin_ctz(non_ascii);
        }
#endif
        if (*p < 128) { ++p; continue; }
        int n = width(*p);
        if (*p < 0xc2 || *p > 0xf4 || n > end-p) return FALLBACK;
        for (int i = 1; i < n; ++i) if ((p[i] & 0xc0) != 0x80) return FALLBACK;
        uint32_t cp = scalar(p, n);
        if ((n == 3 && cp < 0x800) || (n == 4 && cp < 0x10000) ||
            (cp >= 0xd800 && cp <= 0xdfff) || cp >= UNICODE_SIZE) return FALLBACK;
        Byte category = m->unicode[cp];
        if (!normalized && (category & NFC_CHECK)) return NEEDS_NFC;
        p += n;
    }
    return 0;
}

static int kind(const Model *m, const Byte *p) {
    return *p < 128 ? m->ascii[*p] : m->unicode[scalar(p, width(*p))] & KIND_MASK;
}

static const Byte *run(const Model *m, int target, const Byte *p, const Byte *end) {
    while (p < end) {
#if defined(__AVX2__) || defined(__SSE2__)
        if (target == LETTER && (size_t)(end-p) >= sizeof(AsciiBlock)) {
            typedef uint8_t ByteBlock __attribute__((vector_size(sizeof(AsciiBlock))));
            ByteBlock block;
            memcpy(&block, p, sizeof(block));
            unsigned boundary = high_bits((AsciiBlock)(((block | 32) - 'a') > ('z'-'a')));
            if (!boundary) { p += sizeof(block); continue; }
            p += __builtin_ctz(boundary);
            if (*p < 128) break;
        }
#endif
        if (kind(m, p) != target) break;
        p += width(*p);
    }
    return p;
}

static const Byte *piece_end(const Model *m, const Byte *p, const Byte *end) {
#if defined(__AVX2__) || defined(__SSE2__)
    if ((size_t)(end-p) > sizeof(AsciiBlock) && (*p == ' ' || ((unsigned)(*p | 32) - 'a' <= 'z'-'a'))) {
        const Byte *word = p + (*p == ' ');
        typedef uint8_t ByteBlock __attribute__((vector_size(sizeof(AsciiBlock))));
        ByteBlock block;
        memcpy(&block, word, sizeof(block));
        unsigned boundary = high_bits((AsciiBlock)(((block | 32) - 'a') > ('z'-'a')));
        if (boundary && !(boundary & 1)) {
            const Byte *stop = word + __builtin_ctz(boundary);
            if (*stop < 128) return stop;
        }
    }
#endif
    int classic = m->pattern == GPT2;
    if (*p == '\'' && p+1 < end) {
        int fold = classic ? 0 : 32;
        int first = p[1] | fold;
        if (first == 's' || first == 't' || first == 'm' || first == 'd') return p+2;
        if (end-p >= 3) {
            int second = p[2] | fold;
            if (((first == 'r' || first == 'v') && second == 'e') ||
                (first == 'l' && second == 'l')) return p+3;
            if (!classic && (first == 'r' || first == 'v' || first == 'l') && p[2] >= 128 &&
                (m->unicode[scalar(p+2, width(p[2]))] & CASE_FOLD)) return NULL;
        }
        // The regex engine owns Unicode case folding (for example apostrophe + long s).
        if (!classic && p[1] >= 128 && (m->unicode[scalar(p+1, width(p[1]))] & CASE_FOLD)) return NULL;
    }
    int first = kind(m, p);
    const Byte *next = p + width(*p);
    if (first == LETTER) return run(m, LETTER, next, end);
    if (first == NUMBER) {
        if (classic) return run(m, NUMBER, next, end);
        if (m->pattern == THREE_DIGITS)
            for (int i = 1; i < 3 && next < end && kind(m, next) == NUMBER; ++i) next += width(*next);
        return next;
    }
    if (next < end) {
        int second = kind(m, next);
        if (second == LETTER && (classic ? *p == ' ' : *p != '\r' && *p != '\n'))
            return run(m, LETTER, next + width(*next), end);
        if (classic && *p == ' ' && second == NUMBER)
            return run(m, NUMBER, next + width(*next), end);
    }
    if (first == OTHER || (*p == ' ' && next < end && kind(m, next) == OTHER)) {
        next = run(m, OTHER, next, end);
        if (!classic) while (next < end && (*next == '\r' || *next == '\n')) ++next;
        return next;
    }
    const Byte *newline = NULL, *last = p;
    next = p;
    while (next < end && kind(m, next) == SPACE) {
        last = next;
        next += width(*next);
        if (*last == '\r' || *last == '\n') newline = next;
    }
    if (!classic && newline) return newline;
    return next != end && last != p ? last : next;
}

// Grow geometrically while keeping the previous allocation valid on failure.
static void *reserve(void *allocation, size_t *capacity, size_t required, size_t item_size) {
    if (required <= *capacity) return allocation;
    size_t next = *capacity + *capacity / 2;
    if (next < required) next = required;
    if (next > SIZE_MAX / item_size) return NULL;
    void *p = realloc(allocation, next * item_size);
    if (p) *capacity = next;
    return p;
}

typedef struct { int id, prev, next; } Node;
// A packed (rank, left position) orders equal-rank merges from left to right.
typedef struct { uint64_t *items; size_t size, capacity; } Heap;
static int push_pair(Heap *h, int rank, int pos) {
    if (rank == INT32_MAX) return 1;
    if (h->size == h->capacity) {
        uint64_t *p = reserve(h->items, &h->capacity, h->size+1, sizeof(*p));
        if (!p) return 0;
        h->items = p;
    }
    uint64_t item = pair_key(rank, pos);
    size_t i = h->size++;
    while (i && item < h->items[(i-1)/2]) {
        h->items[i] = h->items[(i-1)/2];
        i = (i-1)/2;
    }
    h->items[i] = item;
    return 1;
}

static uint64_t pop_pair(Heap *h) {
    uint64_t first = h->items[0], last = h->items[--h->size];
    size_t at = 0;
    while (at < h->size / 2) {
        size_t child = at * 2 + 1;
        if (child+1 < h->size && h->items[child+1] < h->items[child]) ++child;
        if (last <= h->items[child]) break;
        h->items[at] = h->items[child];
        at = child;
    }
    h->items[at] = last;
    return first;
}

typedef struct {
    const Model *model;
    CacheEntry *cache;
    CacheTail *tails;
    Node *nodes;
    size_t node_capacity, prefix_capacity;
    Byte *prefix;
    Heap heap;
} Encoder;

static int long_piece(Encoder *e, const Byte *p, int n, int *out, int cap) {
    Node *nodes = reserve(e->nodes, &e->node_capacity, (size_t)n, sizeof(*nodes));
    if (!nodes) return OUT_OF_MEMORY;
    e->nodes = nodes;
    Heap *h = &e->heap;
    h->size = 0;
    const Model *m = e->model;
    for (int i = 0; i < n; ++i) {
        nodes[i] = (Node){m->alphabet[p[i]], i-1, i == n-1 ? -1 : i+1};
        if (i && !push_pair(h, m->byte_pairs[p[i-1]][p[i]].rank, i-1)) return OUT_OF_MEMORY;
    }
    while (h->size) {
        uint64_t item = pop_pair(h);
        int rank = (int)(item >> 32), i = (int)(uint32_t)item;
        int j = nodes[i].next;
        if (nodes[i].id < 0 || j < 0) continue;
        Rule r = lookup(m, nodes[i].id, nodes[j].id);
        if (r.rank != rank) continue;
        nodes[i].id = r.token;
        nodes[j].id = -1;
        int prev = nodes[i].prev, next = nodes[i].next = nodes[j].next;
        if (next >= 0) {
            nodes[next].prev = i;
            if (!push_pair(h, lookup(m, r.token, nodes[next].id).rank, i)) return OUT_OF_MEMORY;
        }
        if (prev >= 0 && !push_pair(h, lookup(m, nodes[prev].id, r.token).rank, prev)) return OUT_OF_MEMORY;
    }
    int count = 0;
    for (int i = 0; i >= 0 && count < cap; i = nodes[i].next) out[count++] = nodes[i].id;
    return count;
}

// Both callers provide at least eight readable bytes. Ignore any bytes after the piece.
static uint64_t packed_key(const Byte *p, int n) {
    uint64_t word;
    memcpy(&word, p, sizeof(word));
    unsigned shift = (8u - (unsigned)n) * 8u;
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    return (word << shift) >> shift;
#else
    return (word >> shift) << shift;
#endif
}

static size_t short_slot(uint64_t key) {
#if defined(__SSE4_2__) && defined(__x86_64__)
    return (size_t)__builtin_ia32_crc32di(0, key) & (SHORT_TOKEN_SLOTS - 1);
#else
    return mix(key) & (SHORT_TOKEN_SLOTS - 1);
#endif
}

static uint64_t piece_hash(const Byte *p, int n) {
    uint64_t hash;
    if (n > 8) {
        uint64_t head, tail;
        memcpy(&head, p, 8);
        memcpy(&tail, p+n-8, 8);
        hash = head * UINT64_C(0x9e3779b185ebca87) + tail;
    } else if (n == 8) {
        memcpy(&hash, p, 8);
    } else if (n >= 4) {
        uint32_t head, tail;
        memcpy(&head, p, 4);
        memcpy(&tail, p+n-4, 4);
        hash = (uint64_t)head << 32 | tail;
    } else {
        hash = (uint32_t)p[0] << 16 | (uint32_t)p[1] << 8 | p[2];
    }
    return mix(hash ^ (uint64_t)n);
}

static int piece(Encoder *e, const Byte *p, int n, int *out, int cap) {
    const Model *m = e->model;
    if (n == 1) { *out = m->alphabet[*p]; return 1; }
    if (n == 2) {
        Rule pair = m->byte_pairs[p[0]][p[1]];
        if (pair.rank != INT32_MAX) { *out = pair.token; return 1; }
        *out = m->alphabet[p[0]];
        if (cap == 1) return 1;
        out[1] = m->alphabet[p[1]];
        return 2;
    }
    if (n > SHORT_PIECE) return long_piece(e, p, n, out, cap);
    CacheEntry *insert = NULL;
    uint64_t hash = 0;
    if ((size_t)n <= sizeof(e->tails->key)) {
        hash = piece_hash(p, n);
        size_t slot = hash & (CACHE_SIZE-1);
        insert = &e->cache[slot];
        for (int i = 0; i < 3; ++i) {
            CacheEntry *entry = &e->cache[(slot+i) & (CACHE_SIZE-1)];
            if (!entry->bytes) { insert = entry; break; }
            if (entry->hash != hash || entry->bytes != n) continue;
            CacheTail *tail = &e->tails[entry - e->cache];
            // Up to eight bytes fit in the packed key. The hash permutation is bijective.
            if (n > 8 && memcmp(tail->key, p, (size_t)n)) continue;
            int take = cap < entry->count ? cap : entry->count;
            *out = entry->first;
            if (take > 1) memcpy(out+1, tail->rest, (size_t)(take-1) * sizeof(int));
            return take;
        }
    }
    int ids[SHORT_PIECE];
    Rule pairs[SHORT_PIECE];
    int count = n;
    if (insert && n >= 4 && m->known) {
        size_t slot = hash & m->known_mask;
        for (int probe = 0; probe < 8; ++probe, slot = (slot+1) & m->known_mask) {
            int id = m->known[slot]-1;
            if (id < 0) break;
            if (m->spellings[id].length == n && !memcmp(m->spellings[id].bytes, p, (size_t)n)) {
                ids[0] = id;
                count = 1;
                goto cache_result;
            }
        }
    }
    for (int i = 0; i < n; ++i) ids[i] = m->alphabet[p[i]];
    for (int i = 0; i+1 < n; ++i) pairs[i] = m->byte_pairs[p[i]][p[i+1]];
    while (count > 1) {
        int best = 0;
        for (int i = 1; i+1 < count; ++i) if (pairs[i].rank < pairs[best].rank) best = i;
        if (pairs[best].rank == INT32_MAX) break;
        ids[best] = pairs[best].token;
        --count;
        memmove(ids+best+1, ids+best+2, (size_t)(count-best-1)*sizeof(*ids));
        if (best+1 < count) {
            memmove(pairs+best+1, pairs+best+2, (size_t)(count-best-2)*sizeof(*pairs));
            pairs[best] = lookup(m, ids[best], ids[best+1]);
        }
        if (best > 0) pairs[best-1] = lookup(m, ids[best-1], ids[best]);
    }
cache_result:
    if (insert && count <= 1 + (int)(sizeof(e->tails->rest)/sizeof(int))) {
        CacheTail *tail = &e->tails[insert - e->cache];
        insert->hash = hash;
        insert->first = ids[0];
        insert->bytes = (Byte)n;
        insert->count = (Byte)count;
        if (n > 8) memcpy(tail->key, p, (size_t)n);
        if (count > 1) memcpy(tail->rest, ids+1, (size_t)(count-1)*sizeof(int));
    }
    int take = count < cap ? count : cap;
    memcpy(out, ids, (size_t)take*sizeof(int));
    return take;
}

// Until the first crossing, only the two inner edges can change the boundary pair.
// The child trees have increasing ranks toward the root. Equal ranks merge leftmost.
static int certifies_merge(const Model *m, const int *rules, const int *roots, int a, int b, int rank) {
    int left[sizeof(m->spellings->bytes)], right[sizeof(m->spellings->bytes)];
    int nl = 0, nr = 0;
    while (roots[a] > 0) {
        left[nl++] = a;
        a = rules[3*(size_t)(roots[a]-1)+1];
    }
    while (roots[b] > 0) {
        right[nr++] = b;
        b = rules[3*(size_t)(roots[b]-1)];
    }
    for (;;) {
        int crossing = lookup(m, a, b).rank;
        if (!nl && !nr) return crossing == rank;
        int lrank = nl ? roots[left[nl-1]] - 1 : INT32_MAX;
        int rrank = nr ? roots[right[nr-1]] - 1 : INT32_MAX;
        if (nl && lrank <= crossing && lrank <= rrank) a = left[--nl];
        else if (crossing <= rrank) return 0;
        else b = right[--nr];
    }
}

static int index_spellings(Model *m, int max_id, const int *roots) {
    size_t capacity = m->mask + 1;
    int *known = calloc(capacity, sizeof(*known));
    WordCache *cache = calloc(1, sizeof(*cache));
    if (!known || !cache) { free(known); free(cache); return 0; }
    Encoder e = {.model=m, .cache=cache->entries, .tails=cache->tails};
    ShortToken *short_tokens = calloc(SHORT_TOKEN_SLOTS, sizeof(*short_tokens));
    if (!short_tokens) { free(known); free(cache); return 0; }
    int ids[32];
    for (int id = 0; id <= max_id; ++id) {
        const Spelling *item = &m->spellings[id];
        int n = item->length;
        if (n < 3 || (!roots[id] && (piece(&e, item->bytes, n, ids, n) != 1 || ids[0] != id))) continue;
        if (n <= 8) {
            uint64_t key = packed_key(item->bytes, n);
            ShortToken *slot = &short_tokens[short_slot(key)];
            if (!slot->length) *slot = (ShortToken){key, id, (Byte)n};
        }
        if (n == 3) continue;
        size_t slot = piece_hash(item->bytes, n) & (capacity-1);
        for (int probe = 0; probe < 8; ++probe, slot = (slot+1) & (capacity-1)) {
            if (!known[slot]) { known[slot] = id+1; break; }
        }
    }
    free(cache);
    m->known_mask = capacity-1;
    m->short_tokens = short_tokens;
    m->known = known;
    return 1;
}

// A vocabulary entry qualifies only if the rank-ordered encoder emits that exact ID.
static int build_known_tokens(Model *m, const int *triples, int count) {
    if (count < 4096 || count > (INT32_MAX-256)/2) return 1;
    int ceiling = count * 2 + 256, max_id = 0;
    for (int i = 0; i < 256; ++i) {
        int id = m->alphabet[i];
        if (id < 0 || id >= ceiling) return 1;
        if (id > max_id) max_id = id;
    }
    for (size_t i = 0; i < (size_t)count * 3; ++i) {
        int id = triples[i];
        if (id < 0 || id >= ceiling) return 1;
        if (id > max_id) max_id = id;
    }
    Spelling *spellings = calloc((size_t)max_id+1, sizeof(*spellings));
    if (!spellings) return 0;
    m->spellings = spellings;
    // A byte has root -1. An internal root stores its merge rank plus one, and zero needs replay.
    int *roots = calloc((size_t)max_id+1, sizeof(*roots));
    if (!roots) return 0;
    const int *rules = triples;
    for (int i = 0; i < 256; ++i) {
        roots[m->alphabet[i]] = -1;
        spellings[m->alphabet[i]].bytes[0] = (Byte)i;
        spellings[m->alphabet[i]].length = 1;
    }
    for (int i = 0; i < count; ++i, triples += 3) {
        Spelling *item = &spellings[triples[2]];
        const Spelling *left = &spellings[triples[0]], *right = &spellings[triples[1]];
        size_t n = left->length + right->length;
        if (!left->length || !right->length || n > sizeof(item->bytes)) continue;
        if (!item->length) {
            memcpy(item->bytes, left->bytes, left->length);
            memcpy(item->bytes + left->length, right->bytes, right->length);
            item->length = (Byte)n;
        } else if (roots[triples[2]] || item->length != n || memcmp(item->bytes, left->bytes, left->length)
                   || memcmp(item->bytes + left->length, right->bytes, right->length)) continue;
        if (roots[triples[0]] && roots[triples[1]] && certifies_merge(m, rules, roots, triples[0], triples[1], i))
            roots[triples[2]] = i+1;
    }
    int ok = index_spellings(m, max_id, roots);
    free(roots);
    return ok;
}

static int encode_row(Encoder *e, const Byte *p, int bytes, int cap, int eos, int normalized, int *out) {
    if (!bytes) return 0;
    const Model *m = e->model;
    const Byte *end = p + bytes;
    if (contains_added(m, p, end)) return ADDED_MATCH;
    int status = check_text(m, p, end, normalized);
    if (status) return status;
    if (m->prefix_space && *p != ' ') {
        Byte *prefix = reserve(e->prefix, &e->prefix_capacity, (size_t)bytes+1, 1);
        if (!prefix) return OUT_OF_MEMORY;
        e->prefix = prefix;
        prefix[0] = ' ';
        memcpy(prefix+1, p, (size_t)bytes);
        p = prefix;
        end = p+bytes+1;
    }
    int count = 0;
    while (p < end && count < cap) {
        const Byte *stop = piece_end(m, p, end);
        if (!stop) return FALLBACK;
        int n = (int)(stop-p);
        if (n >= 3 && n <= 8 && end-p >= 8 && m->short_tokens) {
            uint64_t key = packed_key(p, n);
            const ShortToken *single = &m->short_tokens[short_slot(key)];
            if (single->length == n && single->key == key) {
                out[count++] = single->token;
                p = stop;
                continue;
            }
        }
        int length = piece(e, p, n, out+count, cap-count);
        if (length < 0) return length;
        count += length;
        p = stop;
    }
    if (eos >= 0) out[count++] = eos;
    return count;
}

typedef struct { int *ids; size_t size, capacity; } Slab;
typedef struct {
    atomic_int cursor, failed;
    int groups;
    Slab slabs[];
} BatchStorage;

void bpe_batch_free(BatchStorage *batch) {
    if (!batch) return;
    for (int i = 0; i < batch->groups; ++i) free(batch->slabs[i].ids);
    free(batch);
}

typedef struct {
    Model *model;
    const Byte *data;
    const void *offsets;
    int width, rows, cap, eos, normalized;
    uintptr_t *row_ptrs;
    int *lengths;
    BatchStorage *storage;
} Batch;

static int64_t input_offset(const Batch *b, int i) {
    return b->width == 8 ? ((const int64_t *)b->offsets)[i] : ((const int32_t *)b->offsets)[i];
}

static int encode_slab(Encoder *e, Batch *b, int group) {
    int first = group * ROWS_PER_SLAB;
    int rows = b->rows-first < ROWS_PER_SLAB ? b->rows-first : ROWS_PER_SLAB;
    Slab *slab = &b->storage->slabs[group];
    for (int i = first; i < first + rows; ++i) {
        int64_t start = input_offset(b, i), bytes = input_offset(b, i+1) - start;
        b->row_ptrs[i] = slab->size;
        if (bytes < 0 || bytes > INT32_MAX-2) { b->lengths[i] = FALLBACK; continue; }
        if (bytes == 0) { b->lengths[i] = 0; continue; }
        int bound = (int)bytes + e->model->prefix_space;
        if (bound > b->cap) bound = b->cap;
        size_t need = slab->size + (size_t)bound + (b->eos >= 0);
        if (need > slab->capacity) {
            int *ids = reserve(slab->ids, &slab->capacity, need, sizeof(*ids));
            if (!ids) return 0;
            slab->ids = ids;
        }
        int n = encode_row(e, b->data + start, (int)bytes, b->cap, b->eos, b->normalized,
                           slab->ids ? slab->ids + slab->size : NULL);
        if (n == OUT_OF_MEMORY) return 0;
        b->lengths[i] = n;
        if (n > 0) slab->size += (size_t)n;
    }
    // The slab may move while it grows. Publish absolute addresses only when its last row is done.
    for (int i = first; i < first + rows; ++i)
        b->row_ptrs[i] = (uintptr_t)slab->ids + b->row_ptrs[i] * sizeof(int);
    return 1;
}

// Every caller gets a private cache. Keep only as many idle caches as one call can use.
static WordCache *borrow_cache(Model *m) {
    pthread_mutex_lock(&m->cache_lock);
    WordCache *cache = m->available;
    if (cache) {
        m->available = cache->next;
        --m->caches;
    }
    pthread_mutex_unlock(&m->cache_lock);
    return cache ? cache : calloc(1, sizeof(*cache));
}

static void return_cache(Model *m, WordCache *cache) {
    pthread_mutex_lock(&m->cache_lock);
    if (m->caches < m->cache_limit) {
        cache->next = m->available;
        m->available = cache;
        ++m->caches;
        cache = NULL;
    }
    pthread_mutex_unlock(&m->cache_lock);
    free(cache);
}

static void *encode_worker(void *arg) {
    Batch *b = arg;
    Encoder e = {.model = b->model};
    WordCache *cache = borrow_cache(b->model);
    if (!cache) { atomic_store(&b->storage->failed, 1); return NULL; }
    e.cache = cache->entries;
    e.tails = cache->tails;
    while (!atomic_load_explicit(&b->storage->failed, memory_order_relaxed)) {
        int group = atomic_fetch_add_explicit(&b->storage->cursor, 1, memory_order_relaxed);
        if (group >= b->storage->groups) break;
        if (!encode_slab(&e, b, group)) { atomic_store(&b->storage->failed, 1); break; }
    }
    return_cache(b->model, cache);
    free(e.prefix);
    free(e.nodes);
    free(e.heap.items);
    return NULL;
}

static int run_workers(int n, void *(*work)(void *), void *arg) {
    if (n <= 1) { work(arg); return 1; }
    pthread_t *threads = malloc((size_t)(n-1) * sizeof(*threads));
    if (!threads) return 0;
    int started = 0;
    while (started < n-1 && !pthread_create(&threads[started], NULL, work, arg)) ++started;
    if (started == n-1) work(arg);
    for (int i = 0; i < started; ++i) pthread_join(threads[i], NULL);
    free(threads);
    return started == n-1;
}

void *bpe_encode(Model *m, const Byte *data, const void *offsets, int offset_width,
                 int rows, int cap, int eos, int workers, uintptr_t *row_ptrs, int *lengths, int normalized) {
    if (!m || (offset_width != 4 && offset_width != 8) || rows < 0 || workers < 1) return NULL;
    int groups = rows / ROWS_PER_SLAB + (rows % ROWS_PER_SLAB != 0);
    BatchStorage *s = calloc(1, sizeof(*s) + (size_t)groups * sizeof(*s->slabs));
    if (!s) return NULL;
    atomic_init(&s->cursor, 0);
    atomic_init(&s->failed, 0);
    s->groups = groups;
    Batch b = {m, data, offsets, offset_width, rows, cap < 0 ? INT32_MAX : cap, eos, normalized, row_ptrs, lengths, s};
    int active = workers < groups ? workers : groups;
    pthread_mutex_lock(&m->cache_lock);
    if (m->cache_limit < active) m->cache_limit = active;
    pthread_mutex_unlock(&m->cache_lock);
    if (!run_workers(active, encode_worker, &b) || atomic_load(&s->failed)) {
        bpe_batch_free(s);
        return NULL;
    }
    return s;
}

typedef struct {
    const uintptr_t *src;
    const int *offsets;
    int *ids;
    int rows;
    atomic_int cursor;
} Compact;

static void *copy_worker(void *arg) {
    Compact *c = arg;
    for (;;) {
        int group = atomic_fetch_add_explicit(&c->cursor, 1, memory_order_relaxed);
        if (group > (c->rows - 1) / ROWS_PER_SLAB) break;
        int first = group * ROWS_PER_SLAB;
        int stop = c->rows-first < ROWS_PER_SLAB ? c->rows : first+ROWS_PER_SLAB;
        for (int i = first; i < stop;) {
            uintptr_t source = c->src[i];
            int destination = c->offsets[i++];
            // Consecutive native rows occupy one span, including empty rows.
            while (i < stop && c->src[i] == source + (size_t)(c->offsets[i] - destination) * sizeof(int)) ++i;
            int n = c->offsets[i] - destination;
            if (n) memcpy(c->ids + destination, (const void *)source, (size_t)n * sizeof(int));
        }
    }
    return NULL;
}

int bpe_compact(const uintptr_t *src, const int *lengths, int rows, int *offsets, int *ids, int workers) {
    if (rows < 0 || workers < 1) return -1;
    offsets[0] = 0;
    for (int i = 0; i < rows; ++i) {
        if (lengths[i] < 0 || lengths[i] > INT32_MAX - offsets[i]) return -1;
        offsets[i+1] = offsets[i] + lengths[i];
    }
    if (!rows) return 0;
    Compact c = {src, offsets, ids, rows, 0};
    int groups = (rows - 1) / ROWS_PER_SLAB + 1;
    return run_workers(workers < groups ? workers : groups, copy_worker, &c) ? 0 : -1;
}

typedef struct {
    const int32_t *source;
    int32_t order, length, bin, first_ready;
} PackFragment;

typedef struct {
    int32_t size, count, token_cursor, length_cursor, last_fill, next_ready;
} PackBin;

static int pack_fragment_order(const void *a, const void *b) {
    const PackFragment *left = a, *right = b;
    if (left->length == right->length) return left->order - right->order;
    return right->length - left->length;
}

// Among eligible bins, choose the fullest first, preserving TRL's FIFO order on ties.
static int pack_precedes(const PackBin *bins, int32_t left, int32_t right) {
    if (bins[left].size == bins[right].size) return bins[left].last_fill < bins[right].last_fill;
    return bins[left].size > bins[right].size;
}

static void pack_heap_push(int32_t *heap, int32_t size, const PackBin *bins, int32_t bin) {
    while (size > 0) {
        int32_t parent = (size - 1) / 2;
        if (!pack_precedes(bins, bin, heap[parent])) break;
        heap[size] = heap[parent];
        size = parent;
    }
    heap[size] = bin;
}

static void pack_heap_pop(int32_t *heap, int32_t size, const PackBin *bins) {
    int32_t last = heap[size], pos = 0;
    while (pos < size / 2) {
        int32_t child = 2 * pos + 1;
        if (child + 1 < size && pack_precedes(bins, heap[child + 1], heap[child])) ++child;
        if (!pack_precedes(bins, heap[child], last)) break;
        heap[pos] = heap[child];
        pos = child;
    }
    heap[pos] = last;
}

static int32_t pack_bfd(int split, int32_t capacity, int32_t rows, const int32_t *offsets,
                        const int32_t *tokens, const uintptr_t *row_pointers,
                        int32_t *packed_tokens, int32_t *packed_offsets,
                        int32_t *lengths, int32_t *length_offsets) {
    packed_offsets[0] = length_offsets[0] = 0;
    int32_t fragments_count = 0;
    for (int32_t row = 0; row < rows; ++row) {
        int32_t length = offsets[row + 1] - offsets[row];
        if (length > 0) fragments_count += split ? 1 + (length - 1) / capacity : 1;
    }
    if (fragments_count == 0) return 0;
    PackFragment *fragments = malloc((size_t)fragments_count * sizeof(*fragments));
    PackBin *bins = calloc((size_t)fragments_count, sizeof(*bins));
    int32_t *heap = malloc((size_t)fragments_count * sizeof(*heap));
    int32_t bin_count = -1;
    if (!fragments || !bins || !heap) goto done;

    int32_t n = 0;
    for (int32_t row = 0; row < rows; ++row) {
        for (int32_t start = offsets[row]; start < offsets[row + 1];) {
            int32_t remaining = offsets[row + 1] - start;
            int32_t length = remaining < capacity ? remaining : capacity;
            const int32_t *source = row_pointers ? (const int32_t *)row_pointers[row] : tokens + start;
            fragments[n] = (PackFragment){.source = source, .order = n, .length = length, .first_ready = -1};
            ++n;
            if (!split) break;
            start += length;
        }
    }
    qsort(fragments, (size_t)n, sizeof(*fragments), pack_fragment_order);
    int32_t heap_size = 0;
    bin_count = 0;
    for (int32_t i = 0; i < n; ++i) {
        PackFragment *f = &fragments[i];
        for (int32_t k = f->first_ready; k >= 0; k = bins[k].next_ready)
            pack_heap_push(heap, heap_size++, bins, k);
        if (heap_size) {
            f->bin = heap[0];
            pack_heap_pop(heap, --heap_size, bins);
        } else {
            f->bin = bin_count++;
        }
        PackBin *bin = &bins[f->bin];
        bin->size += f->length;
        ++bin->count;
        bin->last_fill = i;
        // Fragments only get shorter. Reinsert this bin at the first fragment it can fit.
        int32_t space = capacity - bin->size;
        if (space >= fragments[n - 1].length) {
            int32_t lo = i + 1, hi = n;
            while (lo < hi) {
                int32_t mid = lo + (hi - lo) / 2;
                if (fragments[mid].length > space) lo = mid + 1;
                else hi = mid;
            }
            if (lo < n) {
                bin->next_ready = fragments[lo].first_ready;
                fragments[lo].first_ready = f->bin;
            }
        }
    }
    for (int32_t i = 0; i < bin_count; ++i) {
        PackBin *bin = &bins[i];
        bin->token_cursor = packed_offsets[i];
        bin->length_cursor = length_offsets[i];
        packed_offsets[i + 1] = bin->token_cursor + bin->size;
        length_offsets[i + 1] = bin->length_cursor + bin->count;
    }
    for (int32_t i = 0; i < n; ++i) {
        PackFragment *f = &fragments[i];
        PackBin *bin = &bins[f->bin];
        memcpy(packed_tokens + bin->token_cursor, f->source, (size_t)f->length * sizeof(*tokens));
        bin->token_cursor += f->length;
        lengths[bin->length_cursor++] = f->length;
    }

done:
    free(heap);
    free(bins);
    free(fragments);
    return bin_count;
}

int32_t pack_rows(int32_t strategy, int32_t capacity, int32_t rows, const int32_t *offsets,
                  const void *source, int32_t *packed_ids, int32_t *packed_offsets,
                  int32_t *lengths, int32_t *length_offsets) {
    if (strategy != 2) {
        // BFD can gather directly from the encoder's per-document slab pointers (strategy 3).
        const uintptr_t *row_pointers = strategy == 3 ? source : NULL;
        return pack_bfd(strategy == 1, capacity, rows, offsets, source, row_pointers, packed_ids,
                        packed_offsets, lengths, length_offsets);
    }
    int32_t bins = 0, pieces = 0, used = 0;
    packed_offsets[0] = length_offsets[0] = 0;
    for (int32_t row = 0; row < rows; ++row) {
        int32_t remaining = offsets[row + 1] - offsets[row];
        while (remaining > 0) {
            int32_t length = remaining < capacity - used ? remaining : capacity - used;
            lengths[pieces++] = length;
            used += length;
            remaining -= length;
            if (used == capacity) {
                packed_offsets[bins + 1] = packed_offsets[bins] + used;
                length_offsets[++bins] = pieces;
                used = 0;
            }
        }
    }
    if (used > 0) {
        packed_offsets[bins + 1] = packed_offsets[bins] + used;
        length_offsets[++bins] = pieces;
    }
    return bins;
}
