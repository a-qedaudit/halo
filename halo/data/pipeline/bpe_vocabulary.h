// Resolve the canonical JSON strings emitted by tokenizers' serializer. Escapes have
// one spelling there, so concatenating two encoded string bodies preserves equality.
typedef struct { const Byte *bytes; size_t length; } VocabText;
typedef struct { const Byte *bytes; int length, id; } VocabSlot;

static const uint64_t vocab_seed = UINT64_C(14695981039346656037);

static int vocab_text(const Byte **cursor, const Byte *end, VocabText *text) {
    const Byte *p = *cursor;
    if (p == end || *p++ != '"') return 0;
    text->bytes = p;
    while (p != end && *p != '"') {
        if (*p++ == '\\') {
            if (p == end) return 0;
            ++p;
        }
    }
    if (p == end) return 0;
    text->length = (size_t)(p - text->bytes);
    *cursor = p + 1;
    return 1;
}

static uint64_t vocab_hash(uint64_t hash, VocabText text) {
    for (size_t i = 0; i < text.length; ++i)
        hash = (hash ^ text.bytes[i]) * UINT64_C(1099511628211);
    return hash;
}

static VocabSlot *vocab_slot(VocabSlot *slots, size_t mask, uint64_t hash, VocabText left, VocabText right) {
    size_t i = hash & mask;
    while (slots[i].bytes) {
        VocabSlot slot = slots[i];
        if ((size_t)slot.length == left.length + right.length && !memcmp(slot.bytes, left.bytes, left.length) &&
            (!right.length || !memcmp(slot.bytes + left.length, right.bytes, right.length)))
            break;
        i = (i + 1) & mask;
    }
    return &slots[i];
}

// Return zero for sparse IDs or a different serialization, and -1 on allocation failure.
int bpe_read_tables(const Byte *json, size_t vocab_begin, size_t vocab_end,
                    size_t pairs_begin, size_t pairs_end, int vocab_size, int pairs, int *triples,
                    const Byte *alphabet, size_t alphabet_length, int *byte_ids) {
    size_t capacity = 1;
    while (capacity <= (size_t)vocab_size * 2) capacity *= 2;
    VocabSlot *slots = calloc(capacity, sizeof(*slots));
    Byte *used = calloc((size_t)vocab_size, 1);
    int status = 0;
    if (!slots || !used) { status = -1; goto done; }
    VocabText empty = {0};
    const Byte *p = json + vocab_begin, *end = json + vocab_end;
    for (int i = 0; i < vocab_size; ++i) {
        VocabText text;
        if (!vocab_text(&p, end, &text) || p == end || *p++ != ':' ||
            p == end || *p < '0' || *p > '9') goto done;
        int id = 0;
        while (p != end && *p >= '0' && *p <= '9') {
            int digit = *p++ - '0';
            if (id > (INT32_MAX - digit) / 10) goto done;
            id = id * 10 + digit;
        }
        if (id >= vocab_size || used[id] || text.length > INT32_MAX) goto done;
        used[id] = 1;
        VocabSlot *slot = vocab_slot(slots, capacity - 1, vocab_hash(vocab_seed, text), text, empty);
        if (slot->bytes) goto done;
        *slot = (VocabSlot){text.bytes, (int)text.length, id};
        if (i + 1 < vocab_size && (p == end || *p++ != ',')) goto done;
    }
    if (p != end) goto done;
    p = alphabet;
    end = p + alphabet_length;
    for (int i = 0; i < 256; ++i) {
        VocabText text;
        if (!vocab_text(&p, end, &text)) goto done;
        VocabSlot *symbol = vocab_slot(slots, capacity - 1, vocab_hash(vocab_seed, text), text, empty);
        if (!symbol->bytes) goto done;
        byte_ids[i] = symbol->id;
        if (i < 255 && (p == end || *p++ != ',')) goto done;
    }
    if (p != end) goto done;
    p = json + pairs_begin;
    end = json + pairs_end;
    for (int i = 0; i < pairs; ++i, triples += 3) {
        VocabText left, right;
        if (p == end || *p++ != '[' || !vocab_text(&p, end, &left) || p == end || *p++ != ',' ||
            !vocab_text(&p, end, &right) || p == end || *p++ != ']') goto done;
        uint64_t hleft = vocab_hash(vocab_seed, left);
        VocabSlot *a = vocab_slot(slots, capacity - 1, hleft, left, empty);
        VocabSlot *b = vocab_slot(slots, capacity - 1, vocab_hash(vocab_seed, right), right, empty);
        VocabSlot *ab = vocab_slot(slots, capacity - 1, vocab_hash(hleft, right), left, right);
        if (!a->bytes || !b->bytes || !ab->bytes) goto done;
        triples[0] = a->id; triples[1] = b->id; triples[2] = ab->id;
        if (i + 1 < pairs && (p == end || *p++ != ',')) goto done;
    }
    status = p == end;
done:
    free(used);
    free(slots);
    return status;
}
