import { expect, test } from "@playwright/test";

test.beforeEach(async ({ page }) => {
  await page.route("http://127.0.0.1:8000/**", async (route) => {
    const endpoint = new URL(route.request().url()).pathname;
    const body = endpoint === "/quality"
      ? { brightness: 70, contrast: 22, blur: 3, flags: ["blur"], review: true }
      : { status: "pending", data: null };
    await route.fulfill({ json: body, headers: { "access-control-allow-origin": "*" } });
  });
});

test("navigates all dashboard sections and presents pending evaluation", async ({ page }) => {
  await page.goto("/");
  const names = ["Patient Screening", "Explainability", "Feature Engineering", "Model Comparison",
    "Evaluation Dashboard", "Error Analysis", "MLOps Pipeline", "Governance and Compliance", "Audit Logs", "Overview"];
  for (const name of names) {
    await page.getByRole("navigation").getByRole("link", { name, exact: true }).click();
    await expect(page.getByRole("heading", { name, exact: true })).toBeVisible();
  }
  await expect(page.getByText("Artifact pending.")).toBeVisible();
});

test("hash navigation survives direct load, refresh, and browser history", async ({ page }) => {
  await page.goto("/#evaluation");
  await expect(page.getByRole("heading", { name: "Evaluation Dashboard", exact: true })).toBeVisible();
  await expect(page.getByRole("navigation").getByRole("link", { name: "Evaluation Dashboard", exact: true }))
    .toHaveAttribute("aria-current", "page");
  await page.reload();
  await expect(page.getByRole("heading", { name: "Evaluation Dashboard", exact: true })).toBeVisible();
  await page.getByRole("navigation").getByRole("link", { name: "Error Analysis", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Error Analysis", exact: true })).toBeVisible();
  await page.goBack();
  await expect(page.getByRole("heading", { name: "Evaluation Dashboard", exact: true })).toBeVisible();
  await page.goForward();
  await expect(page.getByRole("heading", { name: "Error Analysis", exact: true })).toBeVisible();
});

test("allows quality assessment while a model is unavailable", async ({ page }) => {
  await page.goto("/#screening");
  await expect(page.getByText("Prediction unavailable.", { exact: false })).toBeVisible();
  await page.getByLabel("Fundus image").setInputFiles({
    name: "fixture.png", mimeType: "image/png",
    buffer: Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aD1sAAAAASUVORK5CYII=", "base64"),
  });
  await expect(page.getByRole("button", { name: "Run screening" })).toBeDisabled();
  await page.getByRole("button", { name: "Assess quality" }).click();
  await expect(page.getByRole("heading", { name: "Image quality" })).toBeVisible();
});

test("mobile layout fits the viewport", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/#screening");
  await expect(page.getByRole("heading", { name: "Patient Screening" })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});

test("renders a fixture prediction and selected explanation", async ({ page }) => {
  await page.unrouteAll();
  await page.route("http://127.0.0.1:8000/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    const pending = { status: "pending", data: null };
    const fixture = {
      id: "fixture", model_version: "test-fixture", grade: 2,
      probabilities: [0.1, 0.1, 0.5, 0.2, 0.1], confidence: 0.5, status: "review",
      priority: "human_review", quality: { brightness: 88, contrast: 24, blur: 18, flags: ["blur"], review: true },
      model_type: "image-only", missing_features: [], explanation_methods: ["gradcam"],
    };
    const body = path === "/model" ? { status: "available", data: { version: "test-fixture" } }
      : path === "/predict" ? fixture
      : path === "/explain/gradcam" ? { method: "gradcam", class: 2, dark_region_activation: 0.15 }
      : pending;
    await route.fulfill({ json: body, headers: { "access-control-allow-origin": "*" } });
  });
  await page.goto("/#screening");
  await page.getByLabel("Fundus image").setInputFiles({
    name: "fixture.png", mimeType: "image/png", buffer: Buffer.from("local fixture"),
  });
  await page.getByRole("button", { name: "Run screening" }).click();
  await expect(page.getByRole("heading", { name: "Moderate" })).toBeVisible();
  await expect(page.getByText("Human review required.", { exact: false })).toBeVisible();
  await page.getByRole("link", { name: "Explain this prediction" }).click();
  await page.getByRole("button", { name: "Grad-CAM" }).click();
  await expect(page.getByText("gradcam · Moderate")).toBeVisible();
});
