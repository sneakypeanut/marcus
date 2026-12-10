import QtQuick
import Quickshell
import Quickshell.Io
import qs.Ui
import qs.Commons
import qs.Commons as Commons

// Bar widget for the Marcus voice daemon.
//
// Right-click toggles the call, left-click opens the card. The widget polls
// `marcus status` only while the card is open or a call/task is
// active, so an idle bar starts no timers.
BarWidget {
  id: root
  moduleName: "marcus"

  property string callState: "idle"
  property string callSource: ""
  property string avatarMode: "background"
  property bool captionsEnabled: true
  property int activeTasks: 0
  property string lastError: ""
  property bool popupOpen: false
  property var a2uiSurfaces: []
  property string lastAutoOpenedSurface: ""

  readonly property bool live: callState === "live" || callState === "connecting" || callState === "muted"
  readonly property string icon: callState === "muted" ? "󰍭" : "󰍬"
  readonly property string stateLabel: {
    switch (callState) {
    case "connecting": return strings.t("connecting")
    case "live": return strings.t("live")
    case "muted": return strings.t("muted")
    case "error": return strings.t("error")
    default: return strings.t("idle")
    }
  }
  readonly property string sourceLabel: {
    if (callSource === "phone") return strings.t("phone")
    if (callSource === "desktop") return strings.t("desktop")
    return strings.t("noSource")
  }
  readonly property string tooltip: {
    var text = strings.t("tooltip") + " · " + stateLabel
    if (live) text += " · " + sourceLabel
    if (activeTasks > 0) text += " · " + strings.tn("activeTasks", activeTasks).arg(Commons.I18n.formatNumber(activeTasks))
    return text
  }

  implicitWidth: button.implicitWidth
  implicitHeight: button.implicitHeight

  Commons.Translations { id: strings; directory: Qt.resolvedUrl("i18n") }

  function close() { popupOpen = false }

  function refresh() {
    if (!statusProc.running) statusProc.running = true
  }

  function toggleCall() {
    Quickshell.execDetached(["marcus", "call", "toggle"])
    refreshTimer.restart()
  }

  function toggleMute() {
    Quickshell.execDetached(["marcus", "call", "mute"])
    refreshTimer.restart()
  }

  function setAvatarMode(mode) {
    avatarMode = mode
    Quickshell.execDetached(["marcus", "avatar", "mode", mode])
    refreshTimer.restart()
  }

  function toggleAvatarMode() {
    setAvatarMode(avatarMode === "floating" ? "background" : "floating")
  }

  function moveAvatar(anchor) {
    avatarMode = "floating"
    Quickshell.execDetached(["marcus", "avatar", "move", "--anchor", anchor])
    refreshTimer.restart()
  }

  function clearPointer() {
    Quickshell.execDetached(["marcus", "avatar", "clear-point"])
  }

  function toggleCaptions() {
    var next = !captionsEnabled
    captionsEnabled = next
    Quickshell.execDetached(["marcus", "avatar", "captions", next ? "on" : "off"])
    refreshTimer.restart()
  }

  function openViewer() {
    Quickshell.execDetached(["xdg-open", "http://127.0.0.1:9120/"])
  }

  function sendA2uiAction(surfaceId, actionName, contextObj) {
    var ctx = JSON.stringify(contextObj || {})
    Quickshell.execDetached(["marcus", "a2ui-action", String(surfaceId), String(actionName), "--context", ctx])
    refreshTimer.restart()
  }

  function resolveA2uiValue(val, dataModel) {
    if (val === null || val === undefined) return ""
    if (typeof val === "string") return val
    if (typeof val === "object" && val["@path"]) {
      var parts = String(val["@path"]).replace(/^\/+/, "").split("/")
      var cur = dataModel || {}
      for (var i = 0; i < parts.length; i++) {
        if (cur === null || cur === undefined) return ""
        cur = cur[parts[i]]
      }
      return cur === null || cur === undefined ? "" : String(cur)
    }
    return String(val)
  }

  function componentMap(surface) {
    var map = {}
    var comps = (surface && surface.components) ? surface.components : []
    for (var i = 0; i < comps.length; i++) {
      var c = comps[i]
      if (c && c.id) map[String(c.id)] = c
    }
    return map
  }

  function buttonChildIds(surface) {
    var ids = {}
    var comps = (surface && surface.components) ? surface.components : []
    for (var i = 0; i < comps.length; i++) {
      var c = comps[i]
      if (c && c.component === "Button") {
        var props = (c.properties && typeof c.properties === "object") ? c.properties : c
        var ch = props.child !== undefined ? props.child : c.child
        if (typeof ch === "string" && ch !== "") ids[ch] = true
      }
    }
    return ids
  }

  function surfaceTexts(surface) {
    var out = []
    var comps = (surface && surface.components) ? surface.components : []
    var model = (surface && surface.data_model) ? surface.data_model : {}
    var skipIds = buttonChildIds(surface)
    for (var i = 0; i < comps.length; i++) {
      var c = comps[i]
      if (!c) continue
      if (c.id && skipIds[String(c.id)]) continue
      var kind = String(c.component || "")
      var props = (c.properties && typeof c.properties === "object") ? c.properties : c
      if (kind === "Text") {
        var rawText = props.text !== undefined ? props.text : c.text
        var txt = resolveA2uiValue(rawText, model)
        var variant = String(props.variant || c.variant || "body")
        if (txt !== "") out.push({ text: txt, variant: variant })
      } else if (kind === "TextField") {
        var label = resolveA2uiValue(props.label !== undefined ? props.label : c.label, model)
        var val = resolveA2uiValue(props.value !== undefined ? props.value : (props.text !== undefined ? props.text : c.value), model)
        var line = label !== "" ? (label + (val !== "" ? ": " + val : "")) : val
        if (line !== "") out.push({ text: line, variant: "body" })
      }
    }
    return out
  }

  function surfaceButtons(surface) {
    var out = []
    var comps = (surface && surface.components) ? surface.components : []
    var model = (surface && surface.data_model) ? surface.data_model : {}
    var byId = componentMap(surface)
    for (var i = 0; i < comps.length; i++) {
      var c = comps[i]
      if (c && c.component === "Button") {
        var props = (c.properties && typeof c.properties === "object") ? c.properties : c
        var rawLabel = props.label !== undefined ? props.label
          : (props.text !== undefined ? props.text
          : (c.label !== undefined ? c.label
          : (c.text !== undefined ? c.text
          : (props.child !== undefined ? props.child : c.child))))
        if (typeof rawLabel === "string" && byId[rawLabel]) {
          var childComp = byId[rawLabel]
          var childProps = (childComp.properties && typeof childComp.properties === "object") ? childComp.properties : childComp
          rawLabel = childProps.text !== undefined ? childProps.text : childComp.text
        }
        var label = resolveA2uiValue(rawLabel, model)
        var act = (props.action && typeof props.action === "object") ? props.action
          : ((c.action && typeof c.action === "object") ? c.action : {})
        var name = String(act.name || "click")
        out.push({ label: label !== "" ? label : name, name: name, context: act.context || {} })
      }
    }
    return out
  }

  function handleStatus(raw) {
    var text = String(raw || "").trim()
    if (text === "") return
    try {
      var parsed = JSON.parse(text)
      var snapshot = parsed && parsed.snapshot ? parsed.snapshot : parsed
      if (!snapshot) return
      callState = String(snapshot.call_state || "idle")
      callSource = snapshot.call_source ? String(snapshot.call_source) : ""
      if (snapshot.avatar_mode) avatarMode = String(snapshot.avatar_mode)
      if (snapshot.captions_enabled !== undefined) captionsEnabled = Boolean(snapshot.captions_enabled)
      activeTasks = Number(snapshot.active_tasks || 0)
      var allSurfaces = Array.isArray(snapshot.surfaces) ? snapshot.surfaces : []
      var surfaces = []
      for (var i = 0; i < allSurfaces.length; i++) {
        var sf = allSurfaces[i]
        if (sf && Array.isArray(sf.components) && sf.components.length > 0) {
          surfaces.push(sf)
        }
      }
      a2uiSurfaces = surfaces
      if (surfaces.length > 0) {
        var newestObj = surfaces[surfaces.length - 1]
        var newestKey = String(newestObj.surface_id || "") + "@" + String(newestObj.updated_at || "")
        if (newestKey !== "@" && newestKey !== lastAutoOpenedSurface) {
          lastAutoOpenedSurface = newestKey
          popupOpen = true
        }
      } else {
        lastAutoOpenedSurface = ""
      }
      var error = snapshot.last_error ? String(snapshot.last_error) : ""
      if (error === "" && parsed && parsed.ok === false) error = String(parsed.message || "")
      lastError = error.slice(0, 300)
    } catch (e) {
      lastError = strings.t("badStatus")
    }
  }

  Component.onCompleted: refresh()

  // Re-read once shortly after a control action, then let the poll timer take
  // over only while there is something live to show.
  Timer {
    id: refreshTimer
    interval: 400
    repeat: false
    onTriggered: root.refresh()
  }

  Timer {
    id: pollTimer
    interval: 1500
    repeat: true
    running: root.popupOpen || root.live || root.activeTasks > 0 || root.a2uiSurfaces.length > 0
    onTriggered: root.refresh()
  }

  // Push-based SSE listener: zero CPU when idle, instant popup when an A2UI
  // surface or live call event arrives from marcus.
  Process {
    id: sseProc
    running: true
    command: ["curl", "-sN", "http://127.0.0.1:9120/api/events"]

    stdout: SplitParser {
      onRead: function(line) {
        if (String(line).indexOf("data:") === 0) {
          root.refresh()
        }
      }
    }

    onExited: sseReconnectTimer.restart()
  }

  Timer {
    id: sseReconnectTimer
    interval: 3000
    repeat: false
    onTriggered: {
      if (!sseProc.running) sseProc.running = true
    }
  }

  Process {
    id: statusProc
    command: ["marcus", "status"]

    stdout: StdioCollector {
      waitForEnd: true
      onStreamFinished: root.handleStatus(text)
    }

    stderr: StdioCollector {
      waitForEnd: true
      onStreamFinished: {
        var message = String(text || "").trim()
        if (message !== "") root.lastError = message.slice(0, 300)
      }
    }

    onExited: function(exitCode) {
      if (exitCode !== 0 && root.lastError === "") root.lastError = strings.t("daemonOffline")
    }
  }

  WidgetButton {
    id: button
    anchors.fill: parent
    bar: root.bar
    text: root.activeTasks > 0 ? root.icon + " " + root.activeTasks : root.icon
    active: root.callState === "live"
    tooltipText: root.tooltip
    onPressed: function(mouseButton) {
      if (mouseButton === Qt.RightButton) {
        root.toggleCall()
      } else {
        root.popupOpen = !root.popupOpen
        if (root.popupOpen) root.refresh()
      }
    }
  }

  PopupCard {
    id: popup
    anchorItem: root
    bar: root.bar
    owner: root
    open: root.popupOpen
    // Use passive overlay mode when an A2UI card is active so HyprlandFocusGrab
    // doesn't immediately dismiss programmatic popups (or fight across monitors).
    triggerMode: root.a2uiSurfaces.length > 0 ? "hover" : "click"
    contentWidth: popup.fittedContentWidth(Style.space(310))
    contentHeight: popup.fittedContentHeight(column.implicitHeight)

    Column {
      id: column
      anchors.fill: parent
      spacing: Style.space(10)

      Row {
        width: parent.width
        spacing: Style.space(6)

        Text {
          textFormat: Text.PlainText
          text: strings.t("title")
          color: Commons.Color.popups.text
          font.family: root.bar ? root.bar.fontFamily : Style.font.family
          font.pixelSize: Style.font.subtitle
          font.bold: true
          width: parent.width - closeBtn.implicitWidth - Style.space(6)
          anchors.verticalCenter: parent.verticalCenter
        }

        Button {
          id: closeBtn
          text: "✕"
          foreground: Commons.Color.popups.text
          fontFamily: root.bar ? root.bar.fontFamily : Style.font.family
          horizontalPadding: Style.space(6)
          verticalPadding: Style.space(2)
          onClicked: root.close()
        }
      }

      Row {
        width: parent.width
        spacing: Style.space(7)

        Rectangle {
          width: Style.space(8)
          height: Style.space(8)
          radius: width / 2
          anchors.verticalCenter: parent.verticalCenter
          color: root.callState === "live" ? Commons.Color.accent
            : root.callState === "error" ? (root.bar ? root.bar.urgent : Commons.Color.accent)
            : Qt.darker(Commons.Color.popups.text, 1.8)
        }

        Text {
          textFormat: Text.PlainText
          text: root.stateLabel
          color: Commons.Color.popups.text
          font.family: root.bar ? root.bar.fontFamily : Style.font.family
          font.pixelSize: Style.font.body
          font.bold: root.live
          anchors.verticalCenter: parent.verticalCenter
        }

        Text {
          textFormat: Text.PlainText
          text: root.live ? "· " + root.sourceLabel : ""
          visible: root.live
          color: Qt.darker(Commons.Color.popups.text, 1.45)
          font.family: root.bar ? root.bar.fontFamily : Style.font.family
          font.pixelSize: Style.font.bodySmall
          anchors.verticalCenter: parent.verticalCenter
        }
      }

      Text {
        textFormat: Text.PlainText
        text: strings.tn("activeTasks", root.activeTasks).arg(Commons.I18n.formatNumber(root.activeTasks))
        color: root.activeTasks > 0 ? Commons.Color.popups.text : Qt.darker(Commons.Color.popups.text, 1.6)
        font.family: root.bar ? root.bar.fontFamily : Style.font.family
        font.pixelSize: Style.font.bodySmall
        width: parent.width
      }

      Text {
        textFormat: Text.PlainText
        text: root.lastError
        visible: root.lastError !== ""
        color: root.bar ? root.bar.urgent : Commons.Color.popups.text
        font.family: root.bar ? root.bar.fontFamily : Style.font.family
        font.pixelSize: Style.font.caption
        wrapMode: Text.Wrap
        width: parent.width
      }

      Repeater {
        model: root.a2uiSurfaces
        delegate: Rectangle {
          id: surfaceCard
          required property var modelData
          readonly property string sid: String(modelData.surface_id || "")
          width: column.width
          implicitHeight: a2uiCol.implicitHeight + Style.space(16)
          radius: Style.space(8)
          color: Qt.rgba(Commons.Color.accent.r, Commons.Color.accent.g, Commons.Color.accent.b, 0.12)
          border.width: 1
          border.color: Qt.rgba(Commons.Color.accent.r, Commons.Color.accent.g, Commons.Color.accent.b, 0.35)

          Column {
            id: a2uiCol
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.top: parent.top
            anchors.margins: Style.space(8)
            spacing: Style.space(6)

            Repeater {
              model: root.surfaceTexts(surfaceCard.modelData)
              delegate: Text {
                required property var modelData
                textFormat: Text.PlainText
                text: modelData.text
                color: Commons.Color.popups.text
                font.family: root.bar ? root.bar.fontFamily : Style.font.family
                font.pixelSize: (modelData.variant === "subtitle" || modelData.variant === "h1" || modelData.variant === "h2" || modelData.variant === "h3") ? Style.font.body : Style.font.bodySmall
                font.bold: (modelData.variant === "subtitle" || modelData.variant === "h1" || modelData.variant === "h2" || modelData.variant === "h3")
                wrapMode: Text.Wrap
                width: a2uiCol.width
              }
            }

            Flow {
              width: a2uiCol.width
              spacing: Style.space(6)

              Repeater {
                model: root.surfaceButtons(surfaceCard.modelData)
                delegate: Button {
                  required property var modelData
                  text: modelData.label
                  foreground: Commons.Color.popups.text
                  fontFamily: root.bar ? root.bar.fontFamily : Style.font.family
                  horizontalPadding: Style.spacing.controlPaddingX
                  verticalPadding: Style.spacing.controlPaddingY
                  onClicked: root.sendA2uiAction(surfaceCard.sid, modelData.name, modelData.context)
                }
              }
            }
          }
        }
      }

      PanelSeparator { foreground: Commons.Color.popups.text; width: parent.width }

      Row {
        width: parent.width
        spacing: Style.space(6)

        Text {
          textFormat: Text.PlainText
          text: strings.t("avatarMode")
          color: Qt.darker(Commons.Color.popups.text, 1.35)
          font.family: root.bar ? root.bar.fontFamily : Style.font.family
          font.pixelSize: Style.font.bodySmall
          anchors.verticalCenter: parent.verticalCenter
        }

        Button {
          text: (root.avatarMode === "background" ? "● " : "") + strings.t("background")
          foreground: root.avatarMode === "background" ? Commons.Color.accent : Commons.Color.popups.text
          fontFamily: root.bar ? root.bar.fontFamily : Style.font.family
          horizontalPadding: Style.spacing.controlPaddingX
          verticalPadding: Style.spacing.controlPaddingY
          onClicked: root.setAvatarMode("background")
        }

        Button {
          text: (root.avatarMode === "floating" ? "● " : "") + strings.t("floating")
          foreground: root.avatarMode === "floating" ? Commons.Color.accent : Commons.Color.popups.text
          fontFamily: root.bar ? root.bar.fontFamily : Style.font.family
          horizontalPadding: Style.spacing.controlPaddingX
          verticalPadding: Style.spacing.controlPaddingY
          onClicked: root.setAvatarMode("floating")
        }
      }

      Row {
        visible: root.avatarMode === "floating"
        spacing: Style.space(6)

        Button {
          text: strings.t("bottomLeft")
          foreground: Commons.Color.popups.text
          fontFamily: root.bar ? root.bar.fontFamily : Style.font.family
          horizontalPadding: Style.spacing.controlPaddingX
          verticalPadding: Style.spacing.controlPaddingY
          onClicked: root.moveAvatar("bottom-left")
        }

        Button {
          text: strings.t("followTile")
          foreground: Commons.Color.popups.text
          fontFamily: root.bar ? root.bar.fontFamily : Style.font.family
          horizontalPadding: Style.spacing.controlPaddingX
          verticalPadding: Style.spacing.controlPaddingY
          onClicked: root.moveAvatar("tile")
        }

        Button {
          text: strings.t("clearPoint")
          foreground: Commons.Color.popups.text
          fontFamily: root.bar ? root.bar.fontFamily : Style.font.family
          horizontalPadding: Style.spacing.controlPaddingX
          verticalPadding: Style.spacing.controlPaddingY
          onClicked: root.clearPointer()
        }
      }

      Row {
        width: parent.width
        spacing: Style.space(6)

        Text {
          textFormat: Text.PlainText
          text: strings.t("captions")
          color: Qt.darker(Commons.Color.popups.text, 1.35)
          font.family: root.bar ? root.bar.fontFamily : Style.font.family
          font.pixelSize: Style.font.bodySmall
          anchors.verticalCenter: parent.verticalCenter
        }

        Button {
          text: (root.captionsEnabled ? "● " : "○ ") + (root.captionsEnabled ? strings.t("captionsOn") : strings.t("captionsOff"))
          foreground: root.captionsEnabled ? Commons.Color.accent : Commons.Color.popups.text
          fontFamily: root.bar ? root.bar.fontFamily : Style.font.family
          horizontalPadding: Style.spacing.controlPaddingX
          verticalPadding: Style.spacing.controlPaddingY
          onClicked: root.toggleCaptions()
        }
      }

      PanelSeparator { foreground: Commons.Color.popups.text; width: parent.width }

      Row {
        spacing: Style.space(6)

        Button {
          text: strings.t("toggleCall")
          foreground: Commons.Color.popups.text
          fontFamily: root.bar ? root.bar.fontFamily : Style.font.family
          horizontalPadding: Style.spacing.controlPaddingX
          verticalPadding: Style.spacing.controlPaddingY
          onClicked: root.toggleCall()
        }

        Button {
          text: root.callState === "muted" ? strings.t("unmute") : strings.t("mute")
          foreground: Commons.Color.popups.text
          fontFamily: root.bar ? root.bar.fontFamily : Style.font.family
          horizontalPadding: Style.spacing.controlPaddingX
          verticalPadding: Style.spacing.controlPaddingY
          onClicked: root.toggleMute()
        }

        Button {
          text: strings.t("openViewer")
          foreground: Commons.Color.popups.text
          fontFamily: root.bar ? root.bar.fontFamily : Style.font.family
          horizontalPadding: Style.spacing.controlPaddingX
          verticalPadding: Style.spacing.controlPaddingY
          onClicked: root.openViewer()
        }
      }
    }
  }
}
