#pragma once

// Work items of the multi-row verify MoE kernels: one expert's members in chunks spread across grid rows.

namespace tf_exl3 {

// A block's work item: expert place u and its members [m_lo, m_hi). With chunk > 0, grid rows [0, xcap) are the
// extra chunks xitems lists (count first, then place | chunk << 16) and the rest each expert's first chunk.
struct VerifyItem {
    int u, m_lo, m_hi;
};

template <class A>
__device__ __forceinline__ bool verify_item(const A& a, int uc, VerifyItem& it) {
    int y = static_cast<int>(blockIdx.y);
    it.m_lo = 0;
    if (a.chunk > 0) {
        if (y < a.xcap) {
            if (y >= a.xitems[0]) return false;
            const int w = a.xitems[1 + y];
            it.u = w & 0xffff;
            it.m_lo = (w >> 16) * a.chunk;
        } else {
            y -= a.xcap;
            if (y >= uc) return false;
            it.u = (uc - 1) - y;
        }
        it.m_hi = min(it.m_lo + a.chunk, a.maxm);
    } else {
        if (y >= uc) return false;
        it.u = (uc - 1) - y;
        it.m_hi = a.maxm;
    }
    it.u = __builtin_amdgcn_readfirstlane(it.u);
    it.m_lo = __builtin_amdgcn_readfirstlane(it.m_lo);
    it.m_hi = __builtin_amdgcn_readfirstlane(it.m_hi);
    return true;
}

}  // namespace tf_exl3
