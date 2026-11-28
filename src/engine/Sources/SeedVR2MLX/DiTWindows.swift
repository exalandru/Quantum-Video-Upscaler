import Foundation
import MLX

/// One group of equally shaped attention windows.
struct WindowGroup {
    let shape: (t: Int, h: Int, w: Int)
    let count: Int
    let tokenIndex: MLXArray        // int32 [count * len] flat token ids, window-major, (t,h,w) row-major inside
    var length: Int { shape.t * shape.h * shape.w }
}

/// Partition of a (T, H, W) token grid into windows, vectorised: windows of the same shape are batched, so
/// attention runs as a few batched calls instead of one call per window.
struct WindowPlan {
    let groups: [WindowGroup]
    let inverse: MLXArray           // int32 [N]: position in the group-concatenated order of every original token
    let totalWindows: Int
}

private func ceilDiv(_ a: Int, _ b: Int) -> Int { (a + b - 1) / b }

/// numz `make_720Pwindows_bysize` / `make_shifted_720Pwindows_bysize`: ranges (t, h, w) of every window,
/// enumerated in numz order (w outermost, t innermost).
func windowRanges(size: (t: Int, h: Int, w: Int), num: (Int, Int, Int), shifted: Bool)
    -> [(Range<Int>, Range<Int>, Range<Int>)] {
    let (t, h, w) = size
    let scale = (Double(45 * 80) / Double(h * w)).squareRoot()
    // numz round(): banker's rounding on .5; Foundation's .rounded() default is half away from zero.
    func pyRound(_ x: Double) -> Int { Int(x.rounded(.toNearestOrEven)) }
    let rh = pyRound(Double(h) * scale), rw = pyRound(Double(w) * scale)
    let wh = ceilDiv(rh, num.1), ww = ceilDiv(rw, num.2)
    let wt = ceilDiv(min(t, 30), num.0)
    var out: [(Range<Int>, Range<Int>, Range<Int>)] = []
    if !shifted {
        let nt = ceilDiv(t, wt), nh = ceilDiv(h, wh), nw = ceilDiv(w, ww)
        for iw in 0 ..< nw {
            let w0 = iw * ww, w1 = min((iw + 1) * ww, w)
            if w1 <= w0 { continue }
            for ih in 0 ..< nh {
                let h0 = ih * wh, h1 = min((ih + 1) * wh, h)
                if h1 <= h0 { continue }
                for it in 0 ..< nt {
                    let t0 = it * wt, t1 = min((it + 1) * wt, t)
                    if t1 <= t0 { continue }
                    out.append((t0 ..< t1, h0 ..< h1, w0 ..< w1))
                }
            }
        }
        return out
    }
    let st = wt < t ? 0.5 : 0.0, sh = wh < h ? 0.5 : 0.0, sw = ww < w ? 0.5 : 0.0
    var nt = ceilDiv2((Double(t) - st) / Double(wt)), nh = ceilDiv2((Double(h) - sh) / Double(wh)), nw = ceilDiv2((Double(w) - sw) / Double(ww))
    nt = st > 0 ? nt + 1 : 1
    nh = sh > 0 ? nh + 1 : 1
    nw = sw > 0 ? nw + 1 : 1
    func lo(_ i: Int, _ s: Double, _ win: Int) -> Int { max(Int((Double(i) - s) * Double(win)), 0) }          // int() truncates toward 0
    func hi(_ i: Int, _ s: Double, _ win: Int, _ lim: Int) -> Int { min(Int((Double(i) - s + 1) * Double(win)), lim) }
    for iw in 0 ..< nw {
        let w0 = lo(iw, sw, ww), w1 = hi(iw, sw, ww, w)
        if w1 <= w0 { continue }
        for ih in 0 ..< nh {
            let h0 = lo(ih, sh, wh), h1 = hi(ih, sh, wh, h)
            if h1 <= h0 { continue }
            for it in 0 ..< nt {
                let t0 = lo(it, st, wt), t1 = hi(it, st, wt, t)
                if t1 <= t0 { continue }
                out.append((t0 ..< t1, h0 ..< h1, w0 ..< w1))
            }
        }
    }
    return out
}

private func ceilDiv2(_ x: Double) -> Int { Int(x.rounded(.up)) }

func makeWindowPlan(t: Int, h: Int, w: Int, window: (Int, Int, Int), shifted: Bool) -> WindowPlan {
    let ranges = windowRanges(size: (t, h, w), num: window, shifted: shifted)
    // group by shape, keeping first-appearance order
    var order: [String] = []
    var buckets: [String: (shape: (Int, Int, Int), ids: [Int32], count: Int)] = [:]
    for (rt, rh, rw) in ranges {
        let key = "\(rt.count)x\(rh.count)x\(rw.count)"
        if buckets[key] == nil { order.append(key); buckets[key] = ((rt.count, rh.count, rw.count), [], 0) }
        var b = buckets[key]!
        for it in rt { for ih in rh { for iw in rw { b.ids.append(Int32((it * h + ih) * w + iw)) } } }
        b.count += 1
        buckets[key] = b
    }
    var groups: [WindowGroup] = []
    var all: [Int32] = []
    for k in order {
        let b = buckets[k]!
        groups.append(WindowGroup(shape: (b.shape.0, b.shape.1, b.shape.2), count: b.count, tokenIndex: MLXArray(b.ids)))
        all += b.ids
    }
    precondition(all.count == t * h * w, "windows must tile the grid exactly (\(all.count) vs \(t * h * w))")
    var inv = [Int32](repeating: 0, count: all.count)
    for (pos, tok) in all.enumerated() { inv[Int(tok)] = Int32(pos) }
    return WindowPlan(groups: groups, inverse: MLXArray(inv), totalWindows: ranges.count)
}
