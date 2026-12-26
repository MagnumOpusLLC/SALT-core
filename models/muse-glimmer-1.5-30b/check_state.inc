/* Qualification build only, after native generation and all device fences.
 * Hash logical rows, never rejected candidates, spare ring seats or pointers.
 * Append qualification hashes precisely the bytes delivered by EXPORT. */
#include "sha256.h"
static void gl_check_hex(SaltSha256 *s, const char *name) {
    uint8_t b[32];
    salt_sha256_final(s,b);
    printf(",\"%s\":\"",name);
    for (int i=0;i<32;i++) printf("%02x",(unsigned)b[i]);
    putchar('"');
}
static void gl_check_ring(SaltSha256 *s, const uint16_t *x, int width, int cap,
                          int begin, int end) {
    for (int i=begin;i<end;i++)
        salt_sha256_update(s,x+(i%cap)*width,(size_t)width*sizeof(*x));
}
static int gl_check_state(Glimmer *g, int count) {
    SaltSha256 kv, state;
    salt_sha256_init(&kv);
    const int pos=g->position, first=pos>=WINDOW ? pos-WINDOW+1 : 0;
    for (int side=0;side<2;side++) {
        for (int l=0;l<39;l++)
            gl_check_ring(&kv,g->cached[side].local[l],KV,RING,first,pos);
        for (int l=0;l<13;l++) {
            size_t stride=sizeof(SaltFractionalBlock32)*(KV/32);
            salt_sha256_update(&kv,g->cached[side].global[l],(pos<CONTEXT?pos:CONTEXT)*stride);
#ifdef GL_LONG_CUDA
            if (pos>CONTEXT) salt_sha256_update(&kv,gl_long(g)->history[side][l],
                                               (pos-CONTEXT)*stride);
#endif
        }
    }
    state=kv;
    gl_check_hex(&kv,"active_kv_sha256");
#ifdef GL_SESSION_V1
    if (g->session.dir) {
        GlTransfer io = {.fd=-1};
        char id[65];
        salt_sha256_init(&io.hash);
        if (transfer_state(g, &io, id)) return -1;
        printf(",\"active_state_sha256\":\"%s\"", id);
        return 0;
    }
#endif
    /* Independent requests retain their existing qualification domain. */
    salt_sha256_update(&state,GL_FORMAT,sizeof GL_FORMAT);
    const int fields[]={g->count,count,pos,g->selected,g->assisted};
    salt_sha256_update(&state,fields,sizeof fields);
    salt_sha256_update(&state,GL_PROMPT(g),(size_t)g->count*sizeof(int));
    salt_sha256_update(&state,g->output,(size_t)count*sizeof(int));
    if (g->assisted) {
        const GlDraft *d=g->draft;
        salt_sha256_update(&state,&d->context_end,sizeof d->context_end);
        if (d->stats.blocks) for (int l=0;l<DF_LAYERS;l++) {
            gl_check_ring(&state,d->keys[l],DF_KV,CONTEXT,first,d->context_end);
            gl_check_ring(&state,d->values[l],DF_KV,CONTEXT,first,d->context_end);
        }
        salt_sha256_update(&state,d->features,(size_t)(pos-d->context_end)*DF_INPUT*sizeof(float));
    }
    gl_check_hex(&state,"active_state_sha256");
    return 0;
}
