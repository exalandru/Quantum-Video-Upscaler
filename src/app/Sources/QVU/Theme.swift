import SwiftUI
import AppKit

extension Color {
    init(hex: UInt32, opacity: Double = 1) {
        self.init(.sRGB, red: Double((hex >> 16) & 0xff) / 255, green: Double((hex >> 8) & 0xff) / 255, blue: Double(hex & 0xff) / 255, opacity: opacity)
    }
}

/// Tokens copied from the :root block of .hermes/mockups/qvu-main.html.
enum Theme {
    static let bg = Color(hex: 0x0d1117)
    static let panel = Color(hex: 0x151b24)
    static let raised = Color(hex: 0x1c242f)
    static let sunken = Color(hex: 0x10151c)
    static let line = Color(hex: 0x232c3a)
    static let lineSoft = Color(hex: 0x1a212b)
    static let fieldset = Color(hex: 0x1b2330)
    static let text = Color(hex: 0xe8edf5)
    static let muted = Color(hex: 0x93a1b5)
    static let faint = Color(hex: 0x5f6d80)
    static let accent = Color(hex: 0x5eb8ff)
    static let accentLine = Color(hex: 0x1d6fb8)
    static let live = Color(hex: 0x4ade80)
    static let warn = Color(hex: 0xfbbf24)
    static let down = Color(hex: 0xf87171)
    static let liveTint = Color(hex: 0x4ade80, opacity: 0.15)
    static let warnTint = Color(hex: 0xfacc15, opacity: 0.15)
    static let downTint = Color(hex: 0xf87171, opacity: 0.15)
    static let accentTint = Color(hex: 0x5eb8ff, opacity: 0.16)
    static let seed = Color(hex: 0xa78bfa)
    static let prot = Color(hex: 0x5eb8ff)
    static let window = Color(hex: 0x05070a)
    static let windowBorder = Color(hex: 0x2a3342)

    static let s1: CGFloat = 6, s2: CGFloat = 10, s3: CGFloat = 16, s4: CGFloat = 24, s5: CGFloat = 36
    static let radius: CGFloat = 8, radiusLg: CGFloat = 12, radiusXl: CGFloat = 18
    static let controlH: CGFloat = 32

    static func fontXS(_ w: Font.Weight = .regular) -> Font { .system(size: 12, weight: w) }
    static func fontSM(_ w: Font.Weight = .regular) -> Font { .system(size: 13, weight: w) }
    static func fontMD(_ w: Font.Weight = .regular) -> Font { .system(size: 14, weight: w) }
    static let mono = Font.system(size: 12, design: .monospaced)

    static func stageColor(_ k: StageColorKey) -> Color { k == .seedvr2 ? seed : prot }
    enum StageColorKey { case seedvr2, hone }
}

// MARK: - Components

enum TagStyle { case plain, live, warn, down, acc }

struct Tag: View {
    let text: String
    var style: TagStyle = .plain
    var mono = false
    var height: CGFloat = 22
    var body: some View {
        Text(text)
            .font(mono ? Theme.mono : Theme.fontXS())
            .foregroundStyle(fg)
            .lineLimit(1)
            .padding(.horizontal, 9)
            .frame(height: height)
            .background(Capsule().fill(bg))
            .fixedSize()
    }
    var fg: Color { switch style { case .plain: Theme.muted; case .live: Theme.live; case .warn: Theme.warn; case .down: Theme.down; case .acc: Theme.accent } }
    var bg: Color { switch style { case .plain: Theme.raised; case .live: Theme.liveTint; case .warn: Theme.warnTint; case .down: Theme.downTint; case .acc: Theme.accentTint } }
}

struct HeaderLabel: View {
    let text: String
    var body: some View {
        Text(text.uppercased()).font(.system(size: 12, weight: .semibold)).tracking(0.96).foregroundStyle(Theme.faint).lineLimit(1)
    }
}

struct QVUButtonStyle: ButtonStyle {
    enum Kind { case normal, primary, ghost, danger }
    var kind: Kind = .normal
    var height: CGFloat = Theme.controlH
    var fill = false
    @Environment(\.isEnabled) private var enabled
    func makeBody(configuration: Configuration) -> some View {
        let hover = HoverState()
        _ = hover
        return configuration.label
            .font(Theme.fontSM(kind == .primary ? .semibold : .regular))
            .foregroundStyle(fg)
            .padding(.horizontal, 14)
            .frame(maxWidth: fill ? .infinity : nil)
            .frame(height: height)
            .background(RoundedRectangle(cornerRadius: Theme.radius).fill(bg(configuration.isPressed)))
            .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(border, lineWidth: kind == .primary ? 0 : 1))
            .opacity(enabled ? 1 : 0.45)
            .contentShape(RoundedRectangle(cornerRadius: Theme.radius))
    }
    struct HoverState {}
    var fg: Color { switch kind { case .primary: Color(hex: 0x06121f); case .danger: Theme.down; default: Theme.text } }
    func bg(_ pressed: Bool) -> Color {
        switch kind {
        case .primary: Theme.accent.opacity(pressed ? 0.85 : 1)
        case .ghost: pressed ? Theme.raised : .clear
        case .danger: pressed ? Theme.down.opacity(0.25) : .clear
        case .normal: pressed ? Theme.raised : Theme.sunken
        }
    }
    var border: Color { kind == .danger ? Theme.down.opacity(0.4) : Theme.line }
}

/// Round-cornered translucent icon button used for overlay controls.
struct IconButton: View {
    let symbol: String
    var help: String
    var size: CGFloat = 28
    var danger = false
    let action: () -> Void
    @State private var hover = false
    var body: some View {
        Button(action: action) {
            Image(systemName: symbol).font(.system(size: 12, weight: .medium))
                .foregroundStyle(danger && hover ? Theme.down : Theme.text)
                .frame(width: size, height: size)
                .background(RoundedRectangle(cornerRadius: 7).fill(hover ? Theme.raised : Theme.bg.opacity(0.7)))
        }
        .buttonStyle(.plain)
        .onHover { hover = $0 }
        .help(help)
    }
}

struct TextIconButton: View {
    let text: String
    var help: String = ""
    let action: () -> Void
    @State private var hover = false
    var body: some View {
        Button(action: action) {
            Text(text).font(Theme.fontXS(.medium)).foregroundStyle(Theme.text)
                .padding(.horizontal, 10).frame(height: 28)
                .background(RoundedRectangle(cornerRadius: 7).fill(hover ? Theme.raised : Theme.bg.opacity(0.7)))
        }
        .buttonStyle(.plain).onHover { hover = $0 }.help(help)
    }
}

struct QVUSwitch: View {
    @Binding var isOn: Bool
    var body: some View {
        Button { isOn.toggle() } label: {
            ZStack(alignment: isOn ? .trailing : .leading) {
                Capsule().fill(isOn ? Theme.accentLine : Theme.line).frame(width: 34, height: 20)
                Circle().fill(isOn ? Color.white : Theme.muted).frame(width: 14, height: 14).padding(3)
            }
            .animation(.easeOut(duration: 0.15), value: isOn)
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(.isButton)
    }
}

struct SegmentedPill<T: Hashable>: View {
    let options: [T]
    let label: (T) -> String
    @Binding var selection: T
    var height: CGFloat = Theme.controlH
    var fontSize: CGFloat = 13
    var body: some View {
        HStack(spacing: 0) {
            ForEach(options, id: \.self) { o in
                Button { selection = o } label: {
                    Text(label(o)).font(.system(size: fontSize)).lineLimit(1)
                        .foregroundStyle(selection == o ? Theme.text : Theme.muted)
                        .padding(.horizontal, fontSize < 13 ? 9 : 11)
                        .frame(maxHeight: .infinity)
                        .background(RoundedRectangle(cornerRadius: 6).fill(selection == o ? Theme.raised : .clear)
                            .shadow(color: selection == o ? .black.opacity(0.4) : .clear, radius: 1, y: 1))
                }
                .buttonStyle(.plain)
            }
        }
        .padding(2)
        .frame(height: height)
        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
        .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, lineWidth: 1))
        .fixedSize()
    }
}

/// `<select>`-look dropdown.
struct SelectMenu<Content: View>: View {
    let title: String
    var width: CGFloat? = nil
    /// Fill the available width (the title truncates) instead of the fixed width.
    var fill = false
    var maxWidth: CGFloat? = nil
    @ViewBuilder let content: () -> Content
    var body: some View {
        Menu(content: content) {
            HStack(spacing: 8) {
                Text(title).font(Theme.fontSM()).foregroundStyle(Theme.text).lineLimit(1).truncationMode(.middle)
                Spacer(minLength: 0)
                Image(systemName: "chevron.down").font(.system(size: 9, weight: .semibold)).foregroundStyle(Theme.muted)
            }
            .padding(.horizontal, 11)
            .frame(width: fill ? nil : width, height: Theme.controlH)
            .frame(maxWidth: fill ? .infinity : maxWidth)
            .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
            .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, lineWidth: 1))
        }
        .menuStyle(.button).buttonStyle(.plain).menuIndicator(.hidden)
        .fixedSize(horizontal: width == nil && !fill && maxWidth == nil, vertical: true)
    }
}

struct Hint: View {
    let text: String
    var mono = false
    var color: Color = Theme.faint
    var body: some View {
        Text(text).font(mono ? Theme.mono : Theme.fontXS()).foregroundStyle(color).fixedSize(horizontal: false, vertical: true)
    }
}

struct ProgressBars: View {
    /// Segment fractions with colours, e.g. [(0.31, seed), (0, prot)]; each segment's width is share of the whole bar.
    let segments: [(Double, Color)]
    var body: some View {
        GeometryReader { g in
            ZStack(alignment: .leading) {
                Capsule().fill(Theme.line)
                HStack(spacing: 0) {
                    ForEach(Array(segments.enumerated()), id: \.offset) { _, s in
                        Rectangle().fill(s.1).frame(width: g.size.width * max(0, min(1, s.0)))
                    }
                }.clipShape(Capsule())
            }
        }
        .frame(height: 4)
    }
}
