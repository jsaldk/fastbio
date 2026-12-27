// One warp computes one 16 x 16 quadrant of the existing 32 x 32 QK tile.
// Both shared operands store consecutive features. K is already transposed
// relative to the logical right operand. The caller owns the block barriers.
template <int Dim, int Stride, bool BF, class T>
__device__ __forceinline__ void fb_direct_qk(
    const T *q, const T *kt, float *scores, int lane) {
    static_assert(sizeof(T) == 2 && Dim % 16 == 0 && Stride % 8 == 0);
    float d[8] = {};
    const int qi = (lane % 16) * Stride + (lane / 16) * 8;
    const int ki = ((lane % 8) + (lane / 16) * 8) * Stride + (lane & 8);
    #pragma unroll
    for (int k = 0; k < Dim; k += 16) {
        unsigned a[4], b[4];
        unsigned qa = static_cast<unsigned>(__cvta_generic_to_shared(q + qi + k));
        unsigned kb = static_cast<unsigned>(__cvta_generic_to_shared(kt + ki + k));
        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(qa) : "memory");
        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(kb) : "memory");
        #pragma unroll
        for (int half_tile = 0; half_tile < 2; ++half_tile) {
            float *v = d + 4 * half_tile;
            unsigned *u = b + 2 * half_tile;
#define FB_MMA(TYPES) \
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32." TYPES ".f32 " \
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
                         : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]) \
                         : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(u[0]), "r"(u[1]))
            if constexpr (BF) {
                FB_MMA("bf16.bf16");
            } else {
                FB_MMA("f16.f16");
            }
#undef FB_MMA
        }
    }
    const int out = 32 * (lane / 4) + 2 * (lane % 4);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        scores[out + (i / 4) * 8 + ((i / 2) % 2) * 8 * 32 + i % 2] = d[i];
    }
}
