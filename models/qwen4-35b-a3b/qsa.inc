/* Included by attention.c. The MLX package stores the RMS gains directly.
 * Preserve raw keys in canonical state; only grouped keys get norm + RoPE.
 * Reference: SGLang QSAIndexer (c19e9c7d19a8), kernel.py and mqa.py.
 * Salt resolves equal scores by smaller block, then visits tokens in the
 * original causal order, not a device-specific top-k permutation. */
static void index_rotate(float *x, unsigned heads, const unsigned char *gain,
                         uint32_t pos, const Q4BinTextConfig *cfg) {
    for (unsigned h = 0; h < heads; h++) {
        float *v = x + 128 * h, sum = 0.0f;
        for (unsigned i = 0; i < 128; i++) sum += v[i] * v[i];
        float inv = salt_rsqrtf(sum / 128.0f + cfg->rms_norm_eps);
        for (unsigned i = 0; i < 128; i++) {
            uint32_t bits = ((uint32_t)gain[2*i] | (uint32_t)gain[2*i+1] << 8) << 16;
            float g;
            memcpy(&g, &bits, sizeof g);
            v[i] = (v[i] * inv) * g;
        }
    }
    for (unsigned i = 0; i < 32; i++) {
        float angle = (float)pos * salt_powf(cfg->rope_theta, -(float)i / 32.0f);
        float c = salt_cosf(angle), s = salt_sinf(angle);
        for (unsigned h = 0; h < heads; h++) {
            float *v = x + 128 * h;
            float a = v[i], b = v[i+32];
            v[i] = a*c - b*s;
            v[i+32] = b*c + a*s;
        }
    }
}

static int worse(const float *score, unsigned a, unsigned b) {
    return score[a] < score[b] || (score[a] == score[b] && a > b);
}

/* Keep the worst winner at the root. Expand only after the final selection. */
static void select_blocks(const float *score, unsigned groups, unsigned tail,
                          uint16_t *out, unsigned char *included) {
    for (unsigned i = 0; i < groups; i++) {
        if (i < 512) {
            unsigned j = i;
            while (j && worse(score, i, out[(j-1)/2])) {
                out[j] = out[(j-1)/2];
                j = (j-1)/2;
            }
            out[j] = (uint16_t)i;
        } else if (worse(score, out[0], i)) {
            unsigned j = 0;
            while (2*j+1 < 512) {
                unsigned k = 2*j+1;
                if (k+1 < 512 && worse(score, out[k+1], out[k])) k++;
                if (!worse(score, out[k], i)) break;
                out[j] = out[k];
                j = k;
            }
            out[j] = (uint16_t)i;
        }
    }
    memset(included, 0, groups);
    for (unsigned j = 0; j < 512; j++) included[out[j]] = 1;
    unsigned n = 0;
    for (unsigned i = 0; i < groups; i++)
        if (included[i])
            for (unsigned j = 0; j < 4; j++) out[n++] = (uint16_t)(4*i+j);
    for (unsigned j = 0; j < tail; j++) out[n++] = (uint16_t)(4*groups+j);
}

static void index_rows(int tid, void *ctx) {
    Q4Engine *e = ctx;
    Q4AttentionWork *a = &e->work.attn;
    float *score = a->scores[tid];
    for (int t = tid; t < e->batch; t += Q4_WORKERS) {
        unsigned visible = q4_row_position(e) + t + 1, groups = visible / 4;
        if (groups <= 512) continue;
        float *q = a->index + t * 640;
        index_rotate(q, 4, a->index_q_gain, visible-1, &e->config);
        for (unsigned b = 0; b < groups; b++) {
            const float *k = e->compressed[e->layer/4][b];
            float sum = 0.0f;
            for (unsigned h = 0; h < 4; h++) {
                float dot = 0.0f;
                for (unsigned i = 0; i < 128; i++) dot += q[h*128+i] * k[i];
                if (!isfinite(dot)) { e->error[tid] = -1; return; }
                if (dot > 0.0f) sum += dot;
            }
            score[b] = sum / salt_sqrtf(128.0f);
            if (!isfinite(score[b])) { e->error[tid] = -1; return; }
        }
        select_blocks(score, groups, visible % 4, a->selected[t], a->included[tid]);
    }
}

static int index_prepare(Q4Engine *e, const Q4AttentionSource *w, const float *history) {
    Q4AttentionWork *a = &e->work.attn;
    unsigned end = q4_row_position(e) + e->batch;
    if (q4_bin_read_bf16_vector(&e->bin, &w->index_k_norm, 128,
                                a->index_k_gain, sizeof a->index_k_gain)) return -1;
    /* Rebuild from the first group not wholly in the committed prefix.
     * A rejected descendant can never supply a key to another transaction. */
    for (unsigned b = q4_row_position(e) / 4; b < end / 4; b++) {
        float *k = e->compressed[e->layer/4][b];
        for (unsigned j = 0; j < 4; j++) {
            unsigned r = 4*b+j;
            const float *v = r < q4_row_position(e) ? history + r*128 :
                             a->index + (r-q4_row_position(e))*640 + 512;
            for (unsigned i = 0; i < 128; i++) k[i] = j ? k[i]+v[i] : v[i];
        }
        for (unsigned i = 0; i < 128; i++) k[i] *= 0.25f;
        index_rotate(k, 1, a->index_k_gain, 4*b, &e->config);
    }
    if (end < 2052) return 0;
    if (q4_bin_read_bf16_vector(&e->bin, &w->index_q_norm, 128,
                                a->index_q_gain, sizeof a->index_q_gain) ||
        q4_parallel(e, index_rows)) return -1;
    e->indexed_rows += end - (q4_row_position(e) > 2051 ? q4_row_position(e) : 2051);
    return 0;
}
