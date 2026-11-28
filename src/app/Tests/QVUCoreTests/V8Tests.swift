import XCTest
@testable import QVUCore

@MainActor
final class V8Tests: XCTestCase {
    let info = ShotInfo(width: 1920, height: 1080, fps: "24/1", frames: 100, duration: 4)

    func makeTabs(_ n: Int) throws -> TabsModel {
        let t = TabsModel(file: nil, probe: { _ in self.info })
        for i in 0..<n { try t.open(URL(fileURLWithPath: "/tmp/qvu-v8-\(i).mov")) }
        return t
    }

    func testBulkCloseScopes() throws {
        let t = try makeTabs(5)
        let ids = t.tabs.map(\.id)
        XCTAssertEqual(t.tabs(toClose: .others, relativeTo: ids[2]), [ids[0], ids[1], ids[3], ids[4]])
        XCTAssertEqual(t.tabs(toClose: .toTheRight, relativeTo: ids[2]), [ids[3], ids[4]])
        XCTAssertEqual(t.tabs(toClose: .toTheLeft, relativeTo: ids[2]), [ids[0], ids[1]])
        XCTAssertEqual(t.tabs(toClose: .toTheRight, relativeTo: ids[4]), [])
        XCTAssertEqual(t.tabs(toClose: .toTheLeft, relativeTo: ids[0]), [])
        XCTAssertEqual(t.tabs(toClose: .all, relativeTo: ids[2]), ids)
        XCTAssertEqual(t.tabs(toClose: .others, relativeTo: UUID()), [])
    }

    func testBulkCloseKeepsAnchorAndMovesActiveToIt() throws {
        let t = try makeTabs(5)
        let ids = t.tabs.map(\.id)
        XCTAssertEqual(t.activeID, ids[4])
        t.close(t.tabs(toClose: .others, relativeTo: ids[1]), activating: ids[1])
        XCTAssertEqual(t.tabs.map(\.id), [ids[1]])
        XCTAssertEqual(t.activeID, ids[1])
    }

    func testBulkCloseKeepsActiveWhenItSurvives() throws {
        let t = try makeTabs(4)
        let ids = t.tabs.map(\.id)
        t.activate(ids[0])
        t.close(t.tabs(toClose: .toTheRight, relativeTo: ids[1]), activating: ids[1])
        XCTAssertEqual(t.tabs.map(\.id), [ids[0], ids[1]])
        XCTAssertEqual(t.activeID, ids[0])
    }

    func testCloseAllEmptiesTheBar() throws {
        let t = try makeTabs(3)
        t.close(t.tabs(toClose: .all, relativeTo: t.tabs[0].id))
        XCTAssertTrue(t.tabs.isEmpty)
        XCTAssertNil(t.activeID)
    }

    func testSidebarClampKeepsViewerUsable() {
        XCTAssertEqual(SidebarLayout.clamp(100, minimum: 300, total: 1440, other: 320), 300)
        XCTAssertEqual(SidebarLayout.clamp(500, minimum: 300, total: 1440, other: 320), 500)
        // 1180 wide window, right panel 320: the left one stops where the viewer would drop under 480
        XCTAssertEqual(SidebarLayout.clamp(900, minimum: 300, total: 1180, other: 320), 1180 - 320 - 480 - 2)
        // degenerate window: never below the minimum
        XCTAssertEqual(SidebarLayout.clamp(900, minimum: 300, total: 600, other: 320), 300)
    }

    func testClearFinishedRemovesOnlyDoneJobsAndTheirFolders() throws {
        var paths = Paths.testing(home: FileManager.default.temporaryDirectory.appendingPathComponent("qvu-v8-\(UUID().uuidString)"))
        defer { try? FileManager.default.removeItem(at: paths.home) }
        let q = QueueController(paths: paths)
        try? makeHone(models: paths.models)          // offline: Hone counts as installed
        let tab = DocTab.fresh(path: "/v/a.mov", info: info)
        let a = q.enqueue(tab.snapshot()), b = q.enqueue(tab.snapshot()), c = q.enqueue(tab.snapshot())
        q.mutate(a.id) { $0.state = .done }
        q.mutate(c.id) { $0.state = .failed }
        XCTAssertEqual(q.clearFinished(), 1)
        XCTAssertEqual(q.visibleJobs.map(\.id), [b.id, c.id])
        XCTAssertEqual(JobStore(root: paths.jobsDir).loadAll().count, 2)
        XCTAssertEqual(q.clearFinished(), 0)
    }
}
