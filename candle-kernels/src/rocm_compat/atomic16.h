// 16-bit atomic update emulated with a 32-bit CAS on the aligned word that holds it,
// for ROCm releases whose HIP headers lack the __half / bf16 atomicAdd overloads.
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_version.h>

// shortcut: ROCm 7.2 is verified to lack the overloads and pstreet's newer ROCm has them;
// move this bound if an intermediate release lacks them too.
#define CANDLE_ROCM_NEEDS_ATOMIC16 (HIP_VERSION_MAJOR < 7 || (HIP_VERSION_MAJOR == 7 && HIP_VERSION_MINOR <= 2))

template <typename F>
__device__ inline unsigned short candle_atomic_update16(unsigned short* address, F update) {
  unsigned int* word = reinterpret_cast<unsigned int*>(reinterpret_cast<size_t>(address) & ~size_t(3));
  const unsigned int shift = (reinterpret_cast<size_t>(address) & 2) ? 16u : 0u;
  unsigned int old = *word;
  unsigned int assumed;
  do {
    assumed = old;
    const unsigned short current = (unsigned short)(assumed >> shift);
    const unsigned int next =
        (assumed & ~(0xffffu << shift)) | ((unsigned int)update(current) << shift);
    old = atomicCAS(word, assumed, next);
  } while (assumed != old);
  return (unsigned short)(old >> shift);
}
