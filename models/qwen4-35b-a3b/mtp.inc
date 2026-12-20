static int mix_draft(Q4Engine *e, float *x, int n, int gain, int lo, int hi, int inj) {
    Weight p = e->side;
    for (int s = 0; s < 4; s++)
        for (int t = 0; t < n; t++) {
            int i = t * W + s * H;
            norm(x + i, e->normalized + i, p + gain + 2 * s * H, 1, H, 0);
        }
    BF(p + lo, e->normalized, e->down, 256, W, n);
    for (int i = 0; i < 256 * n; i++) {
        float a = e->down[i] * .25f;
        e->activated[i] = a * sig(a);
    }
    BF(p + hi, e->activated, e->up, W, 256, n);
    for (int i = 0; i < n; i++)
        q4_mix_finish(&e->config, e->normalized + i * W, e->down + i * 256, e->up + i * W,
                      e->mixed + i * H, NULL, 0, H);
    if (inj >= 0) {
        BF(p + inj, e->normalized + (n - 1) * W, e->inject, 4, W, 1);
        for (int s = 0; s < 4; s++)
            e->inject[s] = 2.f * sig(e->inject[s] * .25f);
    }
    return 0;
}
#define QMM(name, x, y, r, c, n, b, d)                                                             \
    do {                                                                                           \
        if (mm(e, p + M_##name, p + M_##name##_scales, p + M_##name##_biases, x, y, r, c, n, b,    \
               d))                                                                                 \
            return -1;                                                                             \
    } while (0)
static int draft_prefix(Q4Engine *e, int start, int n, int next) {
    Weight p = e->side;
    for (int t = 0; t < n; t++)
        if (embed_draft(e, t + 1 < n ? e->tokens[t + 1] : next, e->mixed + t * H)) return -1;
    norm(e->mixed, e->normalized, p + M_pre_fc_norm_embedding, n, H, 1);
    BF(p + M_fc_embedding, e->normalized, e->branch, H, H, n);
    norm(e->states, e->normalized, p + M_pre_fc_norm_hidden, n, W, 1);
    BF(p + M_fc_hidden, e->normalized, e->branches, H, H, n * 4);
    for (int i = 0; i < n * W; i++)
        e->branches[i] += e->branch[i / W * H + i % H];
    if (mix_draft(e, e->branches, n, M_ah_hc_norm, M_ah_down, M_ah_up, M_ah_inject)) return -1;
    QMM(att_k, e->mixed, e->key + start * 512, 512, H, n, 8, 0);
    QMM(att_v, e->mixed, e->val + start * 512, 512, H, n, 8, 0);
    for (int t = start; t < start + n; t++)
        for (int h = 0; h < 2; h++)
            rope(e->key + 512 * t + 256 * h, t, p + M_att_k_norm, 256, 32);
    return 0;
}
static int draft(Q4Engine *e, int start, int n, int rows) {
    if (rows != 2 || draft_prefix(e, start, n, e->selected)) return -1;
    Weight p = e->side;
    Q4MoeWork *m = &e->work.moe;
    QMM(att_q, e->mixed + (n - 1) * H, e->up, W, H, 1, 8, 0);
    attend(e, e->up, e->key, e->val, e->gated, start + n - 1, 256, p + M_att_q_norm);
    QMM(att_o, e->gated, e->branch, H, 4096, 1, 8, 0);
    float *last = e->branches + (n - 1) * W;
    if (q4_hyper_inject(&e->config, last, W, e->branch, H, e->inject, 4, e->augmented, W) ||
        mix_draft(e, e->augmented, 1, M_mh_hc_norm, M_mh_down, M_mh_up, M_mh_inject))
        return -1;
    QMM(mlp_gate, e->mixed, m->scores, 256, H, 1, 8, 0);
    if (q4_router_topk(m->scores, 256, 8, m->choices)) return -1;
    QMM(shared_router, e->mixed, m->shared_weight, 1, H, 1, 8, 0);
    QMM(share_gate, e->mixed, m->gate, F, H, 1, 8, 0);
    QMM(share_up, e->mixed, m->up, F, H, 1, 8, 0);
    for (int i = 0; i < F; i++)
        m->gate[i] = m->gate[i] * sig(m->gate[i]) * m->up[i];
    QMM(share_down, m->gate, m->shared, H, F, 1, 8, 0);
    QMM(route_gate, e->mixed, m->gate, F, H, 8, 4, 0);
    QMM(route_up, e->mixed, m->up, F, H, 8, 4, 0);
    for (int i = 0; i < 8 * F; i++)
        m->gate[i] = m->gate[i] * sig(m->gate[i]) * m->up[i];
    QMM(route_down, m->gate, m->output, H, F, 8, 4, 1);
    float sw = sig(m->shared_weight[0]);
    for (int i = 0; i < H; i++) {
        float a = 0;
        for (int k = 0; k < 8; k++)
            a += m->choices[0].weight[k] * m->output[k * H + i];
        e->branch[i] = a + sw * m->shared[i];
    }
    if (q4_hyper_inject(&e->config, e->augmented, W, e->branch, H, e->inject, 4, last, W) ||
        mix_draft(e, last, 1, M_fh_hc_norm, M_fh_down, M_fh_up, -1) ||
        q4_project(e, &e->source.head, 1, e->mixed, m->output))
        return -1;
    int best = 0;
    for (int i = 0; i < V; i++) {
        if (!isfinite(m->output[i])) return -1;
        if (m->output[i] > m->output[best]) best = i;
    }
    e->candidates[1] = best;
    return 2;
}
#undef QMM
