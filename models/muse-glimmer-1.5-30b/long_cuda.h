/* Private trailing seats for the long INT4 resident build. Glimmer,
 * GlDraft, projection descriptors and native frames retain their ABI.
 * All storage belongs to the existing page-aligned work allocation. */
#ifndef GLIMMER_LONG_CUDA_H
#define GLIMMER_LONG_CUDA_H
#if !defined(GL_CUDA_GRAPH) || !defined(GL_RESIDENT) || !defined(GL_INT4)
#error "Long context requires the full CUDA INT4 resident build"
#endif
#include <stddef.h>
enum { GL_POSITIONS = 1048576, GL_IMAGE_SIDE = 128,
       GL_IMAGE_ROWS = GL_IMAGE_SIDE * GL_IMAGE_SIDE, GL_RESIDENT_GB = 32 };
typedef struct {
    float norm[GL_IMAGE_ROWS * VI_D], projected[GL_IMAGE_ROWS * VI_D];
    float queries[GL_IMAGE_ROWS * VI_D], gated[GL_IMAGE_ROWS * VI_D];
    float attention[GL_IMAGE_ROWS * VI_D], up[GL_IMAGE_ROWS * VI_D];
    float mlp[GL_IMAGE_ROWS * VI_F];
    float cosine[GL_IMAGE_ROWS][VI_DIM/2], sine[GL_IMAGE_ROWS][VI_DIM/2];
    unsigned char rgb[GL_IMAGE_ROWS * VI_PATCH * VI_PATCH * 3];
    /* Disjoint layer operands until the stream retires the entire block.
     * The other union member still determines the allocation size. */
    float gain[2][VI_D], shift[2][VI_D], bias[6][VI_F];
    GlProjection projection[6];
} GlLongVision;
typedef struct {
    /* The image tower retires before the first language layer. Only
     * projection operands need to fit the 32-bit offset aperture. */
    union {
        GlLongVision image;
#ifdef GL_BF16_ATTENTION
        struct { uint16_t keys[GL_POSITIONS * KV], values[GL_POSITIONS * KV]; } global;
#else
        struct { float keys[GL_POSITIONS * KV], values[GL_POSITIONS * KV]; } global;
#endif
    } view;
    int prompt[GL_POSITIONS];
    float image_rows[GL_IMAGE_ROWS/4 * H];
    float cosine[GL_POSITIONS-CONTEXT][DIM/2], sine[GL_POSITIONS-CONTEXT][DIM/2];
    SaltFractionalBlock32 history[2][13][(GL_POSITIONS-CONTEXT) * (KV/32)];
#ifdef GL_BF16_ATTENTION
#ifdef GL_BF_SPLIT
    /* The image phase has retired. Reuse its storage for bounded global
     * partial vectors, maxima and denominators, never per-key scores. */
    float scores[512 * VI_HEADS * GL_IMAGE_ROWS];
#else
    float scores[512 * VI_HEADS][GL_IMAGE_ROWS];
#endif
#else
    float scores[DF_ROWS * HEADS][GL_POSITIONS];
#endif
} GlLong;
typedef char GlImageFitsView[(sizeof(GlLongVision) <= 2ull * GL_POSITIONS * KV * sizeof(float)) ? 1 : -1];
#define GL_LONG_OFFSET (sizeof(Glimmer) + sizeof(GlDraft))
typedef char GlLongOffsetsFit[(GL_LONG_OFFSET + sizeof(((GlLong *)0)->view) <= UINT32_MAX &&
    GL_LONG_OFFSET % sizeof(uint64_t) == 0) ? 1 : -1];
#ifdef __CUDACC__
__host__ __device__
#endif
static inline GlLong *gl_long(Glimmer *g) {
    return (GlLong *)((unsigned char *)g + GL_LONG_OFFSET);
}
#define GL_PROMPT(g) (gl_long(g)->prompt)
#define GL_IMAGE_RGB(g) (gl_long(g)->view.image.rgb)
#define GL_STATE_BYTES(g) (sizeof (g)->cached + sizeof ((GlLong *)0)->history)
#endif
