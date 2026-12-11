/* Compiled tree traversal for the portable (non-Metal) scorer.
 *
 * Routes every row through every tree of the packed forest that
 * _pyinfer.PyModel._pack() builds and writes each (row, tree) leaf value.
 * Everything that involves floating-point arithmetic order (the stored
 * projection, the float64 sum across trees) stays in numpy so the result
 * is bit-identical to the pure-numpy path by construction; this file only
 * does comparisons, rounding and integer indexing, mirroring the numpy
 * code line for line:
 *   numeric node:      x <= threshold goes left; NaN follows flags bit 0
 *   categorical node:  bin = rint(x), non-finite or out of [0, numBins-1)
 *                      routes as the missing bin; left iff mask bit set
 *   depth cap:         at most `depth` steps, like the numpy loop
 * Built with plain gcc/clang, no Python headers; loaded through ctypes.
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#define MB_EXPORT __declspec(dllexport)
#else
#define MB_EXPORT __attribute__((visibility("default")))
#endif

/* One heap node, 16 bytes; matches the numpy dtype in _pyinfer._pack. */
typedef struct {
    int32_t feature;        /* < 0: leaf */
    float threshold;
    float leaf;
    uint8_t flags;          /* bit 0 missing-left, bit 1 categorical */
    uint8_t pad[3];
} MBNode;

MB_EXPORT int32_t macboost_infer_abi(void) { return 2; }

/* One step of one row: returns the new position, unchanged at a leaf. */
static inline int64_t mb_step(const MBNode *tree, const uint32_t *masks,
                              const float *x, int64_t pos,
                              int64_t dataBins, float dataBinsF)
{
    const MBNode n = tree[pos];
    if (n.feature < 0) return pos;
    const float v = x[n.feature];
    int left;
    if (masks != NULL && (n.flags & 2u)) {
        int64_t c = dataBins;
        if (isfinite(v)) {
            const float rv = rintf(v);
            if (!(rv < 0.0f) && rv < dataBinsF) c = (int64_t)rv;
        }
        left = (int)((masks[pos * 8 + (c >> 5)] >> (c & 31)) & 1u);
    } else if (isnan(v)) {
        left = (int)(n.flags & 1u);
    } else {
        left = v <= n.threshold;
    }
    return 2 * pos + 1 + (left ? 0 : 1);
}

#define MB_LANES 8

/* Trees outer, rows inner: a tree's nodes stay in L1 while the rows
 * stream. Rows advance MB_LANES at a time so the dependent node loads of
 * independent rows overlap instead of serialising on one pointer chase. */
MB_EXPORT void macboost_infer_leaves(
    const float *X, int64_t rows, int64_t cols,     /* (rows, cols) row-major */
    int64_t trees, const int64_t *off,              /* first node of each tree */
    const MBNode *nodes,
    const uint32_t *catMask,                        /* (nodes, 8) words or NULL */
    int32_t numBins, int32_t depth,
    float *out)                                     /* (rows, trees) */
{
    const int64_t dataBins = (int64_t)numBins - 1;
    const float dataBinsF = (float)dataBins;
    for (int64_t t = 0; t < trees; ++t) {
        const int64_t base = off[t];
        const MBNode *tree = nodes + base;
        const uint32_t *masks = catMask ? catMask + base * 8 : NULL;
        int64_t r = 0;
        for (; r + MB_LANES <= rows; r += MB_LANES) {
            int64_t pos[MB_LANES] = {0};
            for (int32_t d = 0; d < depth; ++d)
                for (int i = 0; i < MB_LANES; ++i)
                    pos[i] = mb_step(tree, masks, X + (r + i) * cols, pos[i],
                                     dataBins, dataBinsF);
            for (int i = 0; i < MB_LANES; ++i)
                out[(r + i) * trees + t] = tree[pos[i]].leaf;
        }
        for (; r < rows; ++r) {
            int64_t pos = 0;
            for (int32_t d = 0; d < depth; ++d)
                pos = mb_step(tree, masks, X + r * cols, pos, dataBins, dataBinsF);
            out[r * trees + t] = tree[pos].leaf;
        }
    }
}
