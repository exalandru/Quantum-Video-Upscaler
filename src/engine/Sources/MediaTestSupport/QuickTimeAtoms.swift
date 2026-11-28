import Foundation

/// A deliberately small, independent QuickTime / ISO-BMFF atom reader for the test targets: the encoder is written with AVAssetWriter,
/// so the file properties are checked WITHOUT AVFoundation (a writer bug and a reader bug cannot cancel each other). Reads only what
/// the tests assert: sample description FourCC, colr, sample counts (stts), sound format, comments.
public struct QuickTimeInfo {
    public struct Video { public var fourCC: String, width: Int, height: Int, samples: Int; public var colr: Colr? }
    public struct Colr { public var kind: String, primaries: Int, transfer: Int, matrix: Int; public var fullRange: Bool? }
    public struct Audio { public var fourCC: String, channels: Int, rate: Double, bits: Int, samples: Int, bigEndian: Bool }
    public var video: Video?
    public var audio: Audio?
    public var comments: [String] = []

    public static func read(_ path: String) throws -> QuickTimeInfo {
        let d = try Data(contentsOf: URL(fileURLWithPath: path))
        var info = QuickTimeInfo()
        func u32(_ o: Int) -> Int { d[o ..< o + 4].reduce(0) { $0 << 8 | Int($1) } }
        func u16(_ o: Int) -> Int { d[o ..< o + 2].reduce(0) { $0 << 8 | Int($1) } }
        func tag(_ o: Int) -> String { String(String.UnicodeScalarView(d[o ..< o + 4].map { Unicode.Scalar($0) })) }   // Latin-1: ©cmt is A9 63 6D 74
        /// children of the container whose payload is [from, to)
        func atoms(_ from: Int, _ to: Int) -> [(type: String, body: Range<Int>)] {
            var out: [(String, Range<Int>)] = []
            var o = from
            while o + 8 <= to {
                var size = u32(o), hdr = 8
                if size == 1 { size = (u32(o + 8) << 32) | u32(o + 12); hdr = 16 } else if size == 0 { size = to - o }
                guard size >= hdr, o + size <= to else { break }
                out.append((tag(o + 4), o + hdr ..< o + size))
                o += size
            }
            return out
        }
        func child(_ r: Range<Int>, _ t: String) -> Range<Int>? { atoms(r.lowerBound, r.upperBound).first { $0.type == t }?.body }
        guard let moov = atoms(0, d.count).first(where: { $0.type == "moov" })?.body else { throw NSError(domain: "qt", code: 1, userInfo: [NSLocalizedDescriptionKey: "no moov in \(path)"]) }
        for trak in atoms(moov.lowerBound, moov.upperBound) where trak.type == "trak" {
            guard let mdia = child(trak.body, "mdia"), let hdlr = child(mdia, "hdlr"), let minf = child(mdia, "minf"),
                  let stbl = child(minf, "stbl"), let stsd = child(stbl, "stsd"), let stts = child(stbl, "stts") else { continue }
            let handler = tag(hdlr.lowerBound + 8)
            var samples = 0
            for i in 0 ..< u32(stts.lowerBound + 4) { samples += u32(stts.lowerBound + 8 + i * 8) }
            let e = stsd.lowerBound + 8                      // first sample description: size, format, 6 reserved, data ref index
            let fcc = tag(e + 4), esz = u32(e)
            if handler == "vide" {
                var v = Video(fourCC: fcc, width: u16(e + 8 + 24), height: u16(e + 8 + 26), samples: samples, colr: nil)
                for a in atoms(e + 8 + 78, e + esz) where a.type == "colr" {
                    let b = a.body.lowerBound, kind = tag(b)
                    v.colr = Colr(kind: kind, primaries: u16(b + 4), transfer: u16(b + 6), matrix: u16(b + 8), fullRange: kind == "nclx" ? (d[b + 10] & 0x80 != 0) : nil)
                }
                info.video = v
            } else if handler == "soun", fcc == "lpcm" {
                // sound description version 2: sampleRate Float64 at +40, channels at +48, bits at +56, flags at +60
                let rate = Double(bitPattern: UInt64(u32(e + 40)) << 32 | UInt64(u32(e + 44)))
                info.audio = Audio(fourCC: fcc, channels: u32(e + 48), rate: rate, bits: u32(e + 56), samples: samples, bigEndian: u32(e + 60) & 2 != 0)
            }
        }
        if let udta = child(moov, "udta") { for a in atoms(udta.lowerBound, udta.upperBound) where a.type == "\u{A9}cmt" {
            info.comments.append(String(decoding: d[a.body.lowerBound + 4 ..< a.body.upperBound], as: UTF8.self))
        } }
        if let meta = child(moov, "meta") {
            // meta is a full box in ISO files and a plain container in QuickTime: skip a version/flags word when the next atom is not hdlr
            var from = meta.lowerBound
            if tag(from + 4) != "hdlr" { from += 4 }
            let kids = atoms(from, meta.upperBound)
            if let keys = kids.first(where: { $0.type == "keys" })?.body, let ilst = kids.first(where: { $0.type == "ilst" })?.body {
                var names: [String] = [], o = keys.lowerBound + 8
                for _ in 0 ..< u32(keys.lowerBound + 4) { let n = u32(o); names.append(String(decoding: d[o + 8 ..< o + n], as: UTF8.self)); o += n }
                // each ilst child's FourCC is the key index (big endian); its `data` child carries the value after 8 bytes (type, locale)
                var pos = ilst.lowerBound
                while pos + 8 <= ilst.upperBound {
                    let sz = u32(pos), key = u32(pos + 4)
                    if let data = atoms(pos + 8, pos + sz).first(where: { $0.type == "data" }), key >= 1, key <= names.count, names[key - 1].hasSuffix("comment") {
                        info.comments.append(String(decoding: d[data.body.lowerBound + 8 ..< data.body.upperBound], as: UTF8.self))
                    }
                    pos += sz
                }
            }
        }
        return info
    }
}
