// Full-page screenshot chunks via CDP, no deps.
const [, , file, outPrefix, chunksArg] = process.argv;
const CH = 1500;
const url = "file://" + file;
const list = await (await fetch("http://127.0.0.1:9222/json/list")).json();
const page = list.find(t => t.type === "page");
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0;
const pending = new Map();
ws.onmessage = ev => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
};
await new Promise(r => ws.onopen = r);
const send = (method, params = {}) => new Promise(res => {
  const i = ++id;
  pending.set(i, res);
  ws.send(JSON.stringify({ id: i, method, params }));
});
await send("Page.enable");
await send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 1200, deviceScaleFactor: 1, mobile: false });
await send("Page.navigate", { url });
await new Promise(r => setTimeout(r, 1500));
const h = (await send("Runtime.evaluate", { expression: "document.documentElement.scrollHeight", returnByValue: true })).result.result.value;
console.log("page height", h);
const want = (chunksArg || "").split(",").filter(Boolean).map(Number);
const n = Math.ceil(h / CH);
const fs = await import("node:fs");
for (let i = 0; i < n; i++) {
  if (want.length && !want.includes(i)) continue;
  const y = i * CH;
  const height = Math.min(CH, h - y);
  const r = await send("Page.captureScreenshot", {
    format: "png", captureBeyondViewport: true,
    clip: { x: 0, y, width: 1440, height, scale: 1 }
  });
  fs.writeFileSync(`${outPrefix}-${String(i).padStart(2, "0")}.png`, Buffer.from(r.result.data, "base64"));
  console.log("chunk", i, "y", y);
}
ws.close();
