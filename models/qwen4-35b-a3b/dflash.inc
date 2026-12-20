static void conv(const float *x, const float *coef, Weight base, float *y, int side, int n) {
    for (int i = 0; i < n * H; i++) {
        int j = i % H, b = side * 2 * H + j, c = i / H * 512 + side * 256 + j / 16;
        float v = (bf(base, b) + coef[c]) * x[i];
        if (i >= H) v += (bf(base, b + H) + coef[c + 128]) * x[i - H];
        if (side)
            y[i] += v;
        else
            y[i] = v;
    }
}
static int kv(Q4Engine *e, size_t a, const float *x, float *k, float *v, int pos, int n) {
    BF(a + 377008384, x, k + pos * 256, 256, H, n);
    BF(a + 394834432, x, v + pos * 256, 256, H, n);
    Weight small = (Weight)e->work.moe.input + 4096;
    SMALL(a + 377008128, 256);
    for (int t = pos; t < pos + n; t++)
        for (int h = 0; h < 2; h++)
            rope(k + t * 256 + h * 128, t, small, 128, 64);
    return 0;
}
static void shortlist_worker(int tid, void *ctx) {
    Q4Engine *e = ctx;
    for (int t = tid; t < e->mat.n; t += Q4_WORKERS) {
        int *ids = e->shortlist[t];
        float *logit = e->work.moe.output + t * V;
        for (int i = 0; i < V; i++) {
            if (!isfinite(logit[i])) {
                e->error[tid] = -1;
                return;
            }
            if (i >= 16 && logit[i] <= logit[ids[15]]) continue;
            int j = i < 16 ? i : 15;
            while (j && logit[i] > logit[ids[j - 1]]) {
                ids[j] = ids[j - 1];
                j--;
            }
            ids[j] = i;
        }
    }
}
static int draft_features(Q4Engine *e, int n) {
    size_t p = 0;
    Weight small = (Weight)e->work.moe.input + 4096;
    Q4MoeWork *m = &e->work.moe;
    BF(p + 255328256, e->features, e->augmented, H, 5 * H, n);
    SMALL(p + 297271296, 4096);
    norm(e->augmented, m->shared, small, n, H, 0);
    return 0;
}
static int draft_prefix(Q4Engine *e, int start, int n, int next) {
    (void)next;
    if (draft_features(e, n)) return -1;
    for (int l = 0; l < 5; l++) {
        size_t off = l * (Q4_CONTEXT + Q4_SPEC_WIDTH) * 256;
        if (kv(e, l * 98607616u, e->work.moe.shared, e->key + off,
               e->val + off, start, n)) return -1;
    }
    return 0;
}
static int draft(Q4Engine *e, int start, int n, int rows) {
    int pos = start + n, extra = rows - 1;
    size_t p = 0;
    Weight small = (Weight)e->work.moe.input + 4096;
    Q4MoeWork *m = &e->work.moe;
    if (draft_features(e, n)) return -1;
    float *x = e->branches, *coef = e->down;
    for (int i = 0; i < rows; i++)
        if (embed_draft(e, i ? 248077 : e->selected, x + i * H)) return -1;
    for (int l = 0; l < 5; l++) {
        size_t a = p + l * 98607616;
        float *k = e->key + l * (Q4_CONTEXT + Q4_SPEC_WIDTH) * 256,
              *v = e->val + l * (Q4_CONTEXT + Q4_SPEC_WIDTH) * 256;
        if (kv(e, a, m->shared, k, v, start, n)) return -1;
        SMALL(a + 299388928, 4096);
        norm(x, e->normalized, small, rows, H, 0);
        BF(a + 297291776, e->normalized, coef, 512, H, rows);
        SMALL(a + 297275392, 16384);
        conv(e->normalized, coef, small, e->mixed, 0, rows);
        if (kv(e, a, e->mixed, k, v, pos, rows)) return -1;
        BF(a + 386445824, e->mixed, e->up, H, H, rows);
        SMALL(a + 386445568, 256);
        for (int t = 0; t < rows; t++)
            attend(e, e->up + t * H, k, v, e->gated + t * H, pos + t, 128, small);
        BF(a + 378056960, e->gated, e->branch, H, H, rows);
        SMALL(a + 297275392, 16384);
        conv(e->branch, coef, small, x, 1, rows);
        SMALL(a + 377004032, 4096);
        norm(x, e->normalized, small, rows, H, 0);
        BF(a + 374906880, e->normalized, coef, 512, H, rows);
        SMALL(a + 374890496, 16384);
        conv(e->normalized, coef, small, e->mixed, 0, rows);
        BF(a + 324558848, e->mixed, m->gate, 6144, H, rows);
        BF(a + 349724672, e->mixed, m->up, 6144, H, rows);
        for (int j = 0; j < rows * 6144; j++)
            m->gate[j] = m->gate[j] * sig(m->gate[j]) * m->up[j];
        BF(a + 299393024, m->gate, e->branch, H, 6144, rows);
        SMALL(a + 374890496, 16384);
        conv(e->branch, coef, small, x, 1, rows);
    }
    SMALL(p + 790313472, 4096);
    norm(x + H, e->mixed, small, extra, H, 0);
    BF(p, e->mixed, e->activated, 256, H, extra);
    if (q4_project(e, &e->source.head, extra, e->mixed, m->output) ||
        q4_parallel(e, shortlist_worker))
        return -1;
    int prev = e->selected, confident = rows;
    for (int t = 0; t < extra; t++) {
        int best = 0;
        float *scores = m->scores;
        SMALL(1048576u + prev * 512u, 512);
        for (int r = 0; r < 16; r++) {
            int id = e->shortlist[t][r];
            float z = 0;
            if (take(e, 128188416u + id * 512u, 512, 4608)) return -1;
            for (int j = 0; j < 256; j++)
                z += bf(small, j) * e->activated[t * 256 + j] * bf(small + 512, j);
            scores[r] = m->output[t * V + id] + z;
            if (!isfinite(scores[r])) return -1;
            if (scores[r] > scores[best]) best = r;
        }
        if (t && confident == rows) {
            float rest = 0;
            for (int r = 0; r < 16; r++)
                if (r != best) rest += salt_expf(scores[r] - scores[best]);
            if (rest >= 1.f) confident = t + 1;
        }
        prev = e->candidates[t + 1] = e->shortlist[t][best];
    }
    return confident;
}
