// Clicking the toolbar icon opens the side panel (panel.html).
chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true }).catch((error) => console.error(error));
