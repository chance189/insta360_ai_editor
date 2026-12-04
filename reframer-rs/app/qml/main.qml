// Reframer window. Layout and wiring only: all behaviour lives in the Rust backend (main.rs).
import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts
import QtQuick.Dialogs
import QtMultimedia

ApplicationWindow {
    id: win
    visible: true
    title: backend.file_name.length ? "Reframer - " + backend.file_name : "Reframer"
    // open fully inside the main screen's usable area (three monitors with mixed scaling here)
    x: Screen.virtualX + 16
    y: Screen.virtualY + 40
    width: Math.min(1600, Screen.desktopAvailableWidth - 32)
    height: Math.min(960, Screen.desktopAvailableHeight - 72)
    minimumWidth: 960
    minimumHeight: 600
    color: "#121316"

    Material.theme: Material.Dark
    Material.accent: "#3d9bff"
    Material.background: "#1b1d21"
    Material.foreground: "#e4e7ec"

    readonly property color panel: "#1b1d21"
    readonly property color line: "#2a2d34"
    readonly property color dim: "#8a93a4"
    readonly property int btnH: 36

    // ---- decode targets: each lens's frames land here, get uploaded and converted by Qt, and feed
    // the 360 shader as textures. They're never drawn themselves (hideSource).
    VideoOutput { id: lens0; width: backend.frame_w; height: backend.frame_h; fillMode: VideoOutput.Stretch }
    VideoOutput { id: lens1; width: backend.frame_w; height: backend.frame_h; fillMode: VideoOutput.Stretch }
    ShaderEffectSource { id: tex0; sourceItem: lens0; hideSource: true; live: true; visible: false
                         textureSize: Qt.size(backend.frame_w, backend.frame_h) }
    ShaderEffectSource { id: tex1; sourceItem: lens1; hideSource: true; live: true; visible: false
                         textureSize: Qt.size(backend.frame_w, backend.frame_h) }
    Component.onCompleted: backend.set_sinks(lens0.videoSink, lens1.videoSink)

    // a list of found moments: colour bar, label, time range; click to jump there
    component EventList: ListView {
        id: list
        Layout.minimumHeight: 120
        clip: true
        spacing: 2
        ScrollBar.vertical: ScrollBar {}
        delegate: Rectangle {
            required property var modelData
            width: list.width
            height: 40
            radius: 4
            color: rowMouse.containsMouse ? "#262a31" : "transparent"
            Rectangle { x: 6; width: 4; height: parent.height - 12; anchors.verticalCenter: parent.verticalCenter; radius: 2; color: modelData.color }
            Column {
                anchors.left: parent.left; anchors.leftMargin: 18; anchors.verticalCenter: parent.verticalCenter
                Label { text: modelData.label; font.pixelSize: 13; color: "#e4e7ec" }
                Label { text: modelData.range; font.pixelSize: 11; color: win.dim; font.family: "Consolas" }
            }
            MouseArea {
                id: rowMouse
                anchors.fill: parent
                hoverEnabled: true
                cursorShape: Qt.PointingHandCursor
                onClicked: backend.seek(modelData.start)
            }
        }
    }

    FileDialog {
        id: openDialog
        title: "Open an Insta360 recording"
        nameFilters: ["Insta360 recordings (*.insv *.lrv)", "All files (*)"]
        onAccepted: backend.open(selectedFile.toString())
    }

    header: ToolBar {
        height: 52
        Material.background: win.panel
        RowLayout {
            anchors.fill: parent
            anchors.leftMargin: 16
            anchors.rightMargin: 12
            spacing: 12
            Label { text: "Reframer"; font.pixelSize: 18; font.weight: Font.DemiBold }
            Label {
                text: backend.file_name
                color: win.dim
                elide: Text.ElideMiddle
                Layout.fillWidth: true
            }
            Button {
                text: "Open recording…"
                implicitWidth: 160; implicitHeight: win.btnH
                onClicked: openDialog.open()
            }
        }
    }

    RowLayout {
        anchors.fill: parent
        spacing: 0

        // ---- left panel
        Rectangle {
            Layout.preferredWidth: 300
            Layout.fillHeight: true
            color: win.panel
            Rectangle { anchors.right: parent.right; width: 1; height: parent.height; color: win.line }
            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 16
                spacing: 8
                Label { text: "RECORDING"; color: win.dim; font.pixelSize: 11; font.weight: Font.DemiBold; font.letterSpacing: 1 }
                Label {
                    text: backend.info_text.length ? backend.info_text : "No recording open."
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                    color: "#c9ced8"
                    lineHeight: 1.25
                }
                Label {
                    text: backend.stab_text
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                    color: backend.stab_available ? "#7fd99a" : win.dim
                }
                Item { Layout.preferredHeight: 10 }
                TabBar {
                    id: findTabs
                    Layout.fillWidth: true
                    currentIndex: backend.start_tab
                    Material.background: win.panel
                    TabButton { text: "Highlights"; implicitHeight: 40 }
                    TabButton { text: "People and animals"; implicitHeight: 40 }
                }
                StackLayout {
                    currentIndex: findTabs.currentIndex
                    Layout.fillWidth: true
                    Layout.fillHeight: true

                    // ---- highlights
                    ColumnLayout {
                        spacing: 8
                        Button {
                            text: backend.hl_busy ? "Finding highlights..." : (backend.hl_items.length ? "Scan again" : "Find highlights")
                            enabled: backend.hl_can_scan && !backend.hl_busy
                            highlighted: !backend.hl_items.length
                            implicitWidth: 220; implicitHeight: win.btnH
                            onClicked: backend.find_highlights()
                        }
                        ProgressBar { visible: backend.hl_busy; value: backend.hl_progress; Layout.fillWidth: true }
                        Label { text: backend.hl_status; color: win.dim; font.pixelSize: 12; wrapMode: Text.Wrap; Layout.fillWidth: true }
                        EventList { model: backend.hl_items; Layout.fillWidth: true; Layout.fillHeight: true }
                    }

                    // ---- people and animals
                    ColumnLayout {
                        spacing: 8
                        Button {
                            text: backend.ev_busy ? "Looking..." : (backend.ev_scanned ? "Scan again" : "Find people & animals")
                            enabled: backend.ev_can_scan && !backend.ev_busy
                            highlighted: !backend.ev_scanned
                            implicitWidth: 220; implicitHeight: win.btnH
                            onClicked: backend.find_people()
                        }
                        ProgressBar { visible: backend.ev_busy; value: backend.ev_progress; Layout.fillWidth: true }
                        Label { text: backend.ev_status; color: win.dim; font.pixelSize: 12; wrapMode: Text.Wrap; Layout.fillWidth: true }
                        CheckBox {
                            text: "Show regulars (" + backend.ev_known_count + ")"
                            visible: backend.ev_known_count > 0
                            checked: backend.ev_show_known
                            onToggled: backend.toggle_show_known()
                            implicitHeight: 36
                        }
                        EventList { model: backend.ev_items; Layout.fillWidth: true; Layout.fillHeight: true }
                    }
                }
                Label {
                    text: "Space play/pause · ←/→ frame · Shift+←/→ 1 s\nDrag to look around · wheel to zoom"
                    color: win.dim
                    font.pixelSize: 12
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                }
            }
        }

        // ---- view + transport
        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0

            Rectangle {
                id: stage
                Layout.fillWidth: true
                Layout.fillHeight: true
                color: "#0c0d0f"

                ShaderEffect {
                    id: view
                    anchors.centerIn: parent
                    width: Math.min(stage.width - 24, (stage.height - 24) * 16 / 9)
                    height: width * 9 / 16
                    property variant front: tex0
                    property variant back: backend.side_by_side > 0.5 ? tex0 : tex1
                    property real yaw: backend.yaw
                    property real pitch: backend.pitch
                    property real roll: 0
                    property real fov: backend.fov
                    property real aspect: width / height
                    property real edge: backend.edge
                    property real sideBySide: backend.side_by_side
                    property vector4d lensFront: Qt.vector4d(backend.lens_front[0], backend.lens_front[1], backend.lens_front[2], backend.lens_front[3])
                    property matrix4x4 stab: backend.stab_matrix
                    onStabChanged: if (backend.selftest_state > 0 || backend.trace) backend.log("shader stab row0 = " + stab.m11.toFixed(3) + " " + stab.m12.toFixed(3) + " " + stab.m13.toFixed(3) + " | row1 = " + stab.m21.toFixed(3) + " " + stab.m22.toFixed(3) + " " + stab.m23.toFixed(3))
                    property vector4d lensBack: Qt.vector4d(backend.lens_back[0], backend.lens_back[1], backend.lens_back[2], backend.lens_back[3])
                    fragmentShader: backend.shader_url

                    MouseArea {
                        anchors.fill: parent
                        property real lastX: 0
                        property real lastY: 0
                        cursorShape: pressed ? Qt.ClosedHandCursor : Qt.OpenHandCursor
                        onPressed: (m) => { lastX = m.x; lastY = m.y }
                        onPositionChanged: (m) => { backend.look(m.x - lastX, m.y - lastY, width); lastX = m.x; lastY = m.y }
                        onWheel: (w) => backend.zoom(w.angleDelta.y)
                    }
                }

                Rectangle {
                    anchors.left: view.left
                    anchors.top: view.top
                    anchors.margins: 10
                    radius: 6
                    color: "#a0000000"
                    width: hud.implicitWidth + 18
                    height: hud.implicitHeight + 12
                    Label {
                        id: hud
                        anchors.centerIn: parent
                        text: backend.status + "\n" + backend.view_text
                        font.pixelSize: 12
                        color: "#dfe3ea"
                    }
                }
            }

            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: 60
                color: win.panel
                Rectangle { width: parent.width; height: 1; color: win.line }
                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 14
                    anchors.rightMargin: 14
                    spacing: 8
                    Button { text: "−1 s"; implicitWidth: 84; implicitHeight: win.btnH; leftPadding: 8; rightPadding: 8; onClicked: backend.seek(backend.position - 1) }
                    Button {
                        text: backend.playing ? "Pause" : "Play"
                        highlighted: true
                        implicitWidth: 96; implicitHeight: win.btnH
                        onClicked: backend.toggle_play()
                    }
                    Button { text: "+1 s"; implicitWidth: 84; implicitHeight: win.btnH; leftPadding: 8; rightPadding: 8; onClicked: backend.seek(backend.position + 1) }
                    Label {
                        text: backend.time_text
                        font.family: "Consolas"
                        font.pixelSize: 15
                        Layout.preferredWidth: 200
                        horizontalAlignment: Text.AlignHCenter
                    }
                    Slider {
                        id: scrub
                        Layout.fillWidth: true
                        from: 0
                        to: Math.max(1, backend.duration)
                        onMoved: backend.seek(value)
                        // people and animal markers, just under the highlight markers
                        Repeater {
                            model: backend.ev_items
                            Rectangle {
                                required property var modelData
                                x: scrub.leftPadding + modelData.start / scrub.to * scrub.availableWidth
                                width: Math.max(3, (modelData.end - modelData.start) / scrub.to * scrub.availableWidth)
                                y: scrub.topPadding + scrub.availableHeight / 2 + 7
                                height: 4
                                radius: 2
                                color: modelData.color
                                opacity: 0.85
                            }
                        }
                        // highlight markers along the track
                        Repeater {
                            model: backend.hl_items
                            Rectangle {
                                required property var modelData
                                x: scrub.leftPadding + modelData.start / scrub.to * scrub.availableWidth
                                width: Math.max(3, (modelData.end - modelData.start) / scrub.to * scrub.availableWidth)
                                y: scrub.topPadding + scrub.availableHeight / 2 - 11
                                height: 5
                                radius: 2
                                color: modelData.color
                                opacity: 0.9
                            }
                        }
                    }
                    Binding { target: scrub; property: "value"; value: backend.position; when: !scrub.pressed }
                    Button {
                        text: "Stabilize"
                        checkable: true
                        checked: backend.stab_on
                        enabled: backend.stab_available
                        implicitWidth: 112; implicitHeight: win.btnH
                        onClicked: backend.toggle_stab()
                    }
                    Button { text: "Level"; implicitWidth: 80; implicitHeight: win.btnH; onClicked: backend.level() }
                }
            }
        }
    }

    // self-test (reframer FILE --selftest OUT.png): screenshot, play, screenshot, quit
    Timer {
        interval: 1500
        running: backend.selftest_state === 1 || backend.selftest_state === 3
        onTriggered: {
            backend.selftest_grab(win)
            if (backend.selftest_state === 4) Qt.quit()
        }
    }
    Timer {
        interval: Math.max(1, backend.selftest_play_ms)
        running: backend.selftest_state === 2
        onTriggered: backend.selftest_next()
    }

    Shortcut { sequence: "Space"; onActivated: backend.toggle_play() }
    Shortcut { sequence: "Right"; onActivated: backend.step(1) }
    Shortcut { sequence: "Left"; onActivated: backend.step(-1) }
    Shortcut { sequence: "Shift+Right"; onActivated: backend.seek(backend.position + 1) }
    Shortcut { sequence: "Shift+Left"; onActivated: backend.seek(backend.position - 1) }
}
