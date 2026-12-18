"use strict";

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create({
      id: "shieldlocal-inspect-link",
      title: "Inspect Link with ShieldLocal (Offline)",
      contexts: ["link"],
    });
    chrome.contextMenus.create({
      id: "shieldlocal-inspect-selection",
      title: "Inspect Selected Text with ShieldLocal (Offline)",
      contexts: ["selection"],
    });
  });
});

chrome.contextMenus.onClicked.addListener(async (info) => {
  const payload = {
    url: info.linkUrl ? String(info.linkUrl).slice(0, 2048) : "",
    text: info.selectionText ? String(info.selectionText).slice(0, 8000) : "",
    source: "context_menu",
  };
  await chrome.storage.session.set({ pendingInspection: payload });
  try {
    await chrome.action.openPopup();
  } catch (_err) {
    chrome.windows.create({
      url: chrome.runtime.getURL("popup.html"),
      type: "popup",
      width: 430,
      height: 600,
    });
  }
});
