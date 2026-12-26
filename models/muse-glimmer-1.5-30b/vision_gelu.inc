/* The tower uses Gaussian GELU, not Gemma's tanh gate. Evaluate x Phi(x)
 * with the central normal-integral series, then the continued fraction for
 * the smaller tail. Fixed evaluation order; no platform libm erf. */
#ifdef __CUDACC__
__device__
#endif
static float gl_image_gelu(float x) {
    float a = x < 0 ? -x : x;
    if (a >= 14.0f) return x > 0 ? x : 0.0f;
    double density = 0.39894228040143267794 * GL_IMAGE_EXP(-0.5f * a * a);
    double tail;
    if (a < 2.0f) {
        double sum = 1.0;
        for (int k = 33; k >= 3; k -= 2) sum = 1.0 + (double)a * a * sum / k;
        tail = 0.5 - a * density * sum;
    } else {
        double fraction = 0.0;
        for (int k = 32; k >= 1; k--) fraction = k / (a + fraction);
        tail = density / (a + fraction);
    }
    return (float)(x * (x < 0 ? tail : 1.0 - tail));
}
