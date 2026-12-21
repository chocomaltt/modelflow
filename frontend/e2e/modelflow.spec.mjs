import { chromium } from '@playwright/test'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

const BASE_URL = process.env.MODELFLOW_URL || 'http://127.0.0.1:8000'
const SHOT_DIR =
  process.env.MODELFLOW_SHOT_DIR || path.join(os.tmpdir(), 'modelflow-e2e-shots')

fs.mkdirSync(SHOT_DIR, { recursive: true })

async function main() {
  const launchOpts = {
    headless: true,
    args: ['--no-sandbox', '--disable-dev-shm-usage'],
  }
  if (process.env.CHROME_PATH) {
    launchOpts.executablePath = process.env.CHROME_PATH
  }
  const browser = await chromium.launch(launchOpts)
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } })
  const errors = []
  page.on('pageerror', (e) => errors.push(`pageerror: ${e.message}`))
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(`console.error: ${m.text()}`)
  })

  try {
    console.log('1. Loading ModelFlow at', BASE_URL)
    await page.goto(BASE_URL, { waitUntil: 'networkidle' })
    await page.getByText('ModelFlow').first().waitFor({ timeout: 15000 })

    // Wait for bootstrap health/capabilities so framework buttons are enabled
    await page.waitForTimeout(1000)

    console.log('2. Selecting Dataset node -> Iris -> Prepare')
    await page.locator('[data-node-type="Dataset"]').click()
    await page.getByRole('button', { name: /Iris \(tabular/i }).click()
    await page.getByRole('button', { name: 'Prepare Dataset' }).waitFor({ timeout: 15000 })
    await page.getByRole('button', { name: 'Prepare Dataset' }).click()
    await page.getByText('Prepared Metadata').waitFor({ timeout: 15000 })

    console.log('3. Applying template tabular_mlp_classifier')
    await page.getByRole('button', { name: 'Templates' }).click()
    await page.getByRole('button', { name: /Tabular MLP Classifier/i }).click()
    await page.waitForTimeout(800)

    console.log('4. Configuring TensorFlow Trainer (3 epochs, keras + tflite dynamic)')
    await page.locator('[data-node-type="Trainer"]').click()
    const epochsInput = page.locator('div[title*="Maximum training epochs"] input[type="number"]')
    await epochsInput.fill('3')

    // Add second export row: tflite / dynamic
    await page.getByRole('button', { name: 'Add export' }).click()
    await page.locator('select[aria-label="Export format 1"]').selectOption('tflite')
    await page.locator('select[aria-label="Export quantization 1"]').selectOption('dynamic')
    await page.waitForTimeout(500)
    await page.screenshot({ path: path.join(SHOT_DIR, 'canvas_iris_ready.png') })

    console.log('5. Training with TensorFlow/Keras...')
    await page.getByRole('button', { name: 'Train', exact: true }).click()
    await page.locator('section span', { hasText: /^done$/i }).waitFor({ timeout: 90000 })
    await page.waitForTimeout(600)
    await page.screenshot({ path: path.join(SHOT_DIR, 'tf_training_charts.png') })

    console.log('6. Checking TF Exports table...')
    await page.getByRole('button', { name: /Exports \(/ }).click()
    await page.waitForTimeout(400)
    const tfRows = await page.locator('section tbody tr').count()
    if (tfRows !== 2) throw new Error(`Expected 2 TF export rows, got ${tfRows}`)
    await page.screenshot({ path: path.join(SHOT_DIR, 'tf_exports_table.png') })

    console.log('7. Switching to PyTorch (3 epochs, pt_state_dict + onnx dynamic_int8)')
    await page.locator('[data-node-type="Trainer"]').click()
    await page.getByRole('button', { name: 'PyTorch' }).click()
    await page.waitForTimeout(300)
    const epochsInputPt = page.locator('div[title*="Maximum training epochs"] input[type="number"]')
    await epochsInputPt.fill('3')
    await page.getByRole('button', { name: 'Add export' }).click()
    await page.locator('select[aria-label="Export format 1"]').selectOption('onnx')
    await page.locator('select[aria-label="Export quantization 1"]').selectOption('dynamic_int8')
    await page.waitForTimeout(500)

    console.log('8. Training with PyTorch...')
    await page.getByRole('button', { name: 'Train', exact: true }).click()
    await page.locator('section span', { hasText: /^done$/i }).waitFor({ timeout: 90000 })
    await page.waitForTimeout(600)
    await page.getByRole('button', { name: /Exports \(/ }).click()
    await page.waitForTimeout(400)
    const ptRows = await page.locator('section tbody tr').count()
    if (ptRows !== 2) throw new Error(`Expected 2 PyTorch export rows, got ${ptRows}`)
    await page.screenshot({ path: path.join(SHOT_DIR, 'torch_exports_table.png') })

    await page.getByRole('button', { name: 'Confusion' }).click()
    await page.waitForTimeout(300)
    await page.screenshot({ path: path.join(SHOT_DIR, 'torch_confusion.png') })

    if (errors.length > 0) {
      throw new Error(`Console/page errors detected:\n${errors.join('\n')}`)
    }
    console.log('E2E PASSED! Screenshots written to', SHOT_DIR)
  } finally {
    await browser.close()
  }
}

main().catch((err) => {
  console.error(err)
  process.exit(1)
})
