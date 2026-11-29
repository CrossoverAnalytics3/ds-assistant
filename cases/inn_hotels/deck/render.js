// Render deck.html to ../INNHotels_Business_Presentation.pdf, and slide PNGs for review.
// Usage: node render.js [--png]
const { chromium } = require("playwright");
const fs = require("fs");
const path = require("path");

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
  await page.goto("file://" + path.join(__dirname, "deck.html"), { waitUntil: "networkidle" });
  await page.pdf({
    path: path.join(__dirname, "..", "INNHotels_Business_Presentation.pdf"),
    width: "1280px", height: "720px", printBackground: true, preferCSSPageSize: true,
  });
  const over = await page.evaluate(() => [...document.querySelectorAll(".slide")].map((s, i) => {
    const f = s.querySelector(".footer");
    if (!f) return null;
    const bottom = Math.max(...[...s.querySelectorAll("h1, p, li, td, th, img, .stat, .rec")].map(e => e.getBoundingClientRect().bottom));
    return bottom > f.getBoundingClientRect().top - 4 ? i + 1 : null;
  }).filter(Boolean));
  console.log("slides overlapping the footer:", JSON.stringify(over));
  if (process.argv.includes("--png")) {
    fs.mkdirSync(path.join(__dirname, "png"), { recursive: true });
    const slides = await page.$$(".slide");
    for (let i = 0; i < slides.length; i++) {
      await slides[i].screenshot({ path: path.join(__dirname, "png", `slide${String(i + 1).padStart(2, "0")}.png`) });
    }
  }
  await browser.close();
})();
