// End-to-end: the real backend (fresh seeded DB, scripted fake LLM) serving static/.
// Run: npm run test:e2e   (needs uv; starts tests/frontend/e2e/server.py)
import { defineConfig, devices } from '@playwright/test';

const PORT = Number(process.env.E2E_PORT ?? 8766);

export default defineConfig({
  testDir: './e2e',
  workers: 1, // one server, one scripted LLM
  fullyParallel: false,
  reporter: process.env.CI ? [['list'], ['html', { open: 'never' }]] : 'list',
  use: { baseURL: `http://127.0.0.1:${PORT}`, trace: 'retain-on-failure' },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],
  webServer: {
    command: `cd ../.. && uv run python tests/frontend/e2e/server.py --port ${PORT}`,
    url: `http://127.0.0.1:${PORT}/api/health`,
    reuseExistingServer: false,
    timeout: 120_000,
  },
});
