import { fileURLToPath } from "node:url";
import { OcctKernel } from "../ts/src/index.js";

/** Instantiate a fresh real native guest for a test suite. */
export async function loadTestKernel() {
    const jsPath = fileURLToPath(new URL("../dist/occt-wasm.js", import.meta.url));
    const wasm = fileURLToPath(new URL("../dist/occt-wasm.wasm", import.meta.url));
    const createModule = (await import(jsPath)).default;
    const mod = await import("../ts/src/index.js");
    const kernel = await OcctKernel.init({ createModule, wasm });
    return { kernel, mod };
}
