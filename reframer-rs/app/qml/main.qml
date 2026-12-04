import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

ApplicationWindow {
    id: win
    visible: true
    width: Math.min(1280, Screen.desktopAvailableWidth - 40)
    height: Math.min(800, Screen.desktopAvailableHeight - 60)
    x: Screen.virtualX + 20
    y: Screen.virtualY + 40
    title: "Reframer"
    color: "#16181d"

    ColumnLayout {
        anchors.centerIn: parent
        spacing: 12
        Label {
            text: "Reframer"
            color: "#e4e7ec"
            font.pixelSize: 22
            font.weight: Font.DemiBold
            Layout.alignment: Qt.AlignHCenter
        }
        Label {
            text: backend.info
            color: "#8a93a4"
            font.family: "Consolas"
            font.pixelSize: 14
        }
        Button {
            text: "Close"
            Layout.alignment: Qt.AlignHCenter
            onClicked: Qt.quit()
        }
    }
}
