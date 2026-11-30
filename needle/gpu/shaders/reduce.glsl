// reduce.glsl - workgroup sum / max. Needs WG (power of 2, = local_size_x) and "shared float red[WG]" before it.
// Author: Billal Boumedine - https://github.com/BoumedineBillal
// SPDX-License-Identifier: Apache-2.0
// Call from uniform control flow only (every thread of the workgroup).
float wg_sum(float v) {
    uint t = gl_LocalInvocationID.x;
    red[t] = v;
    barrier();
    for (uint s = WG / 2u; s > 0u; s >>= 1u) {      // tree: half the threads add the other half
        if (t < s) red[t] += red[t + s];
        barrier();
    }
    float r = red[0];
    barrier();                                     // red[] can be used again
    return r;
}

float wg_max(float v) {
    uint t = gl_LocalInvocationID.x;
    red[t] = v;
    barrier();
    for (uint s = WG / 2u; s > 0u; s >>= 1u) {
        if (t < s) red[t] = max(red[t], red[t + s]);
        barrier();
    }
    float r = red[0];
    barrier();
    return r;
}
