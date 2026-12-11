// Rebuild the two indexes by replaying every spelling and compare all occupied and empty slots.
#include "fast_text_ops.c"

int shortcuts_match(const int *alphabet, const int *merges, int count) {
    Byte *classes = calloc(UNICODE_SIZE, 1);
    if (!classes) return -1;
    Model *m = bpe_create(alphabet, merges, count, GPT2, NULL, NULL, 0, 0, classes);
    free(classes);
    if (!m || !m->known) { bpe_free(m); return -1; }
    ShortToken *short_tokens = m->short_tokens;
    int *known = m->known;
    m->short_tokens = NULL;
    m->known = NULL;
    int max_id = 0;
    for (int i = 0; i < 256; ++i) if (alphabet[i] > max_id) max_id = alphabet[i];
    for (size_t i = 0; i < (size_t)count * 3; ++i) if (merges[i] > max_id) max_id = merges[i];
    int match = -1;
    int *roots = calloc((size_t)max_id+1, sizeof(*roots));
    if (roots && index_spellings(m, max_id, roots)) {
        match = !memcmp(known, m->known, (m->known_mask+1) * sizeof(*known));
        for (size_t i = 0; i < SHORT_TOKEN_SLOTS && match; ++i) {
            ShortToken a = short_tokens[i], b = m->short_tokens[i];
            match = a.key == b.key && a.token == b.token && a.length == b.length;
        }
    }
    free(roots);
    free(short_tokens);
    free(known);
    bpe_free(m);
    return match;
}
