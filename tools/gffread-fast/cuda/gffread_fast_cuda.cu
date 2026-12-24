#include "../include/gffread_fast_cuda.h"

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#if defined(CUDA_VERSION) && (CUDA_VERSION >= 13000)
#define GFF_CUDA_FLAVOR "cuda13"
#elif defined(CUDA_VERSION) && (CUDA_VERSION >= 12000)
#define GFF_CUDA_FLAVOR "cuda12"
#else
#define GFF_CUDA_FLAVOR "cuda"
#endif

#define GFF_EXPORT __attribute__((visibility("default")))

__constant__ uint8_t c_comp_lut[256] = {
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','T','V','G','H','N','N','C','D','N','N','M','N','K','N','N',
    'N','N','Y','S','A','A','B','W','X','R','N','N','N','N','N','N',
    'N','T','V','G','H','N','N','C','D','N','N','M','N','K','N','N',
    'N','N','Y','S','A','A','B','W','X','R','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
};

__constant__ uint8_t c_nt4_lut[256] = {
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,0,4,1,4,4,4,2,4,4,4,4,4,4,4,4,
    4,4,4,4,3,3,4,4,4,4,4,4,4,4,4,4,
    4,0,4,1,4,4,4,2,4,4,4,4,4,4,4,4,
    4,4,4,4,3,3,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
};

__constant__ uint8_t c_codon_lut[64] = {
    'K','N','K','N', 'T','T','T','T', 'R','S','R','S', 'I','I','M','I',
    'Q','H','Q','H', 'P','P','P','P', 'R','R','R','R', 'L','L','L','L',
    'E','D','E','D', 'A','A','A','A', 'G','G','G','G', 'V','V','V','V',
    '.','Y','.','Y', 'S','S','S','S', '.','C','W','C', 'L','F','L','F',
};

__global__ void k_extract_segments(
    const uint8_t *__restrict__ genome,
    const GffCudaSeg *__restrict__ segs,
    size_t n_segs,
    uint8_t *__restrict__ dna_out
) {
    size_t idx = (size_t)blockIdx.x;
    if (idx >= n_segs) return;
    GffCudaSeg s = segs[idx];
    uint32_t len = s.seg_len;
    const uint8_t *src = genome + s.genome_off;
    uint8_t *dst = dna_out + s.dst_off;
    if (s.is_rev) {
        for (uint32_t i = threadIdx.x; i < len; i += blockDim.x) {
            dst[i] = c_comp_lut[src[len - 1u - i]];
        }
    } else {
        for (uint32_t i = threadIdx.x; i < len; i += blockDim.x) {
            uint8_t c = src[i];
            if (c >= 'a' && c <= 'z') c = (uint8_t)(c - 32);
            dst[i] = c;
        }
    }
}

__global__ void k_translate_cds(
    const uint8_t *__restrict__ dna,
    const GffCudaCds *__restrict__ cds,
    size_t n_cds,
    uint8_t *__restrict__ prot_out,
    uint8_t *__restrict__ flags_out
) {
    size_t idx = (size_t)blockIdx.x;
    if (idx >= n_cds) return;
    GffCudaCds c = cds[idx];
    uint32_t n = c.n_codons;
    const uint8_t *src = dna + c.dna_off;
    uint8_t *dst = prot_out + c.prot_off;
    uint32_t local_internal_stop = 0;

    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        uint8_t b0 = c_nt4_lut[src[i * 3u]];
        uint8_t b1 = c_nt4_lut[src[i * 3u + 1u]];
        uint8_t b2 = c_nt4_lut[src[i * 3u + 2u]];
        uint8_t aa = ((b0 | b1 | b2) >= 4) ? 'X' : c_codon_lut[(b0 << 4) | (b1 << 2) | b2];
        dst[i] = aa;
        if (aa == '.' && i + 1u < n) {
            local_internal_stop = 1u;
        }
    }

    if (flags_out) {
        unsigned int any_stop = __syncthreads_or((int)local_internal_stop);
        if (threadIdx.x == 0) {
            uint8_t f = 0;
            if (any_stop) f |= 1u;
            if (n > 0) {
                uint8_t a0 = c_nt4_lut[src[0]], a1 = c_nt4_lut[src[1]], a2 = c_nt4_lut[src[2]];
                uint8_t first_aa = ((a0 | a1 | a2) >= 4) ? 'X' : c_codon_lut[(a0 << 4) | (a1 << 2) | a2];
                if (first_aa == 'M') f |= 2u;
                size_t lo = (size_t)(n - 1u) * 3u;
                uint8_t z0 = c_nt4_lut[src[lo]], z1 = c_nt4_lut[src[lo + 1]], z2 = c_nt4_lut[src[lo + 2]];
                uint8_t last_aa = ((z0 | z1 | z2) >= 4) ? 'X' : c_codon_lut[(z0 << 4) | (z1 << 2) | z2];
                if (last_aa == '.') f |= 4u;
            }
            flags_out[idx] = f;
        }
    }
}

extern "C" {

GFF_EXPORT const char *gff_cuda_flavor(void) {
    return GFF_CUDA_FLAVOR;
}

GFF_EXPORT int gff_cuda_probe(
    int device_id,
    char *name_out,
    size_t name_cap,
    int *cc_major,
    int *cc_minor
) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        return GFF_CUDA_ERR_RUNTIME;
    }
    if (device_id < 0 || device_id >= count) {
        return GFF_CUDA_ERR_RUNTIME;
    }
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) {
        return GFF_CUDA_ERR_RUNTIME;
    }
    if (name_out && name_cap > 0) {
        strncpy(name_out, prop.name, name_cap - 1);
        name_out[name_cap - 1] = '\0';
    }
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    return GFF_CUDA_OK;
}

GFF_EXPORT int gff_cuda_extract_and_translate(
    int device_id,
    const uint8_t *genome,
    size_t genome_len,
    const GffCudaSeg *segs,
    size_t n_segs,
    uint8_t *dna_out,
    size_t dna_out_len,
    const GffCudaCds *cds,
    size_t n_cds,
    uint8_t *prot_out,
    size_t prot_out_len,
    uint8_t *cds_flags_out
) {
    if (!genome || genome_len == 0 || !segs || n_segs == 0 || !dna_out || dna_out_len == 0) {
        return GFF_CUDA_ERR_ARG;
    }
    if (cudaSetDevice(device_id) != cudaSuccess) {
        return GFF_CUDA_ERR_RUNTIME;
    }

    uint8_t *d_genome = nullptr;
    GffCudaSeg *d_segs = nullptr;
    uint8_t *d_dna = nullptr;
    GffCudaCds *d_cds = nullptr;
    uint8_t *d_prot = nullptr;
    uint8_t *d_flags = nullptr;
    int rc = GFF_CUDA_OK;

    if (cudaMalloc(&d_genome, genome_len) != cudaSuccess) { rc = GFF_CUDA_ERR_RUNTIME; goto out; }
    if (cudaMalloc(&d_segs, n_segs * sizeof(GffCudaSeg)) != cudaSuccess) { rc = GFF_CUDA_ERR_RUNTIME; goto out; }
    if (cudaMalloc(&d_dna, dna_out_len) != cudaSuccess) { rc = GFF_CUDA_ERR_RUNTIME; goto out; }

    if (cudaMemcpy(d_genome, genome, genome_len, cudaMemcpyHostToDevice) != cudaSuccess) { rc = GFF_CUDA_ERR_RUNTIME; goto out; }
    if (cudaMemcpy(d_segs, segs, n_segs * sizeof(GffCudaSeg), cudaMemcpyHostToDevice) != cudaSuccess) { rc = GFF_CUDA_ERR_RUNTIME; goto out; }

    {
        dim3 grid((unsigned int)n_segs);
        dim3 block(128);
        k_extract_segments<<<grid, block>>>(d_genome, d_segs, n_segs, d_dna);
        if (cudaGetLastError() != cudaSuccess) { rc = GFF_CUDA_ERR_RUNTIME; goto out; }
    }

    if (n_cds > 0 && cds && prot_out && prot_out_len > 0) {
        if (cudaMalloc(&d_cds, n_cds * sizeof(GffCudaCds)) != cudaSuccess) { rc = GFF_CUDA_ERR_RUNTIME; goto out; }
        if (cudaMalloc(&d_prot, prot_out_len) != cudaSuccess) { rc = GFF_CUDA_ERR_RUNTIME; goto out; }
        if (cds_flags_out) {
            if (cudaMalloc(&d_flags, n_cds) != cudaSuccess) { rc = GFF_CUDA_ERR_RUNTIME; goto out; }
        }
        if (cudaMemcpy(d_cds, cds, n_cds * sizeof(GffCudaCds), cudaMemcpyHostToDevice) != cudaSuccess) { rc = GFF_CUDA_ERR_RUNTIME; goto out; }
        dim3 grid((unsigned int)n_cds);
        dim3 block(128);
        k_translate_cds<<<grid, block>>>(d_dna, d_cds, n_cds, d_prot, d_flags);
        if (cudaGetLastError() != cudaSuccess) { rc = GFF_CUDA_ERR_RUNTIME; goto out; }
        if (cudaMemcpy(prot_out, d_prot, prot_out_len, cudaMemcpyDeviceToHost) != cudaSuccess) { rc = GFF_CUDA_ERR_RUNTIME; goto out; }
        if (cds_flags_out && d_flags) {
            if (cudaMemcpy(cds_flags_out, d_flags, n_cds, cudaMemcpyDeviceToHost) != cudaSuccess) { rc = GFF_CUDA_ERR_RUNTIME; goto out; }
        }
    }

    if (cudaMemcpy(dna_out, d_dna, dna_out_len, cudaMemcpyDeviceToHost) != cudaSuccess) { rc = GFF_CUDA_ERR_RUNTIME; goto out; }
    if (cudaDeviceSynchronize() != cudaSuccess) { rc = GFF_CUDA_ERR_RUNTIME; goto out; }

out:
    if (d_flags) cudaFree(d_flags);
    if (d_prot) cudaFree(d_prot);
    if (d_cds) cudaFree(d_cds);
    if (d_dna) cudaFree(d_dna);
    if (d_segs) cudaFree(d_segs);
    if (d_genome) cudaFree(d_genome);
    return rc;
}

GFF_EXPORT void gff_cuda_cleanup(void) {
    cudaDeviceReset();
}

} /* extern "C" */
