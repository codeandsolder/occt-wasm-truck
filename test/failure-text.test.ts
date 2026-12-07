/**
 * OCCT raises some failures with no text. The facade names the operation and the exception, so
 * the error does not read "makeBox: ". The code stays the one for an OCCT failure.
 */
/* eslint-disable @typescript-eslint/no-explicit-any */
import { describe, it, expect, beforeAll, afterEach, afterAll } from "vitest";
import { loadTestKernel } from "./kernel-fixture.js";


let kernel: any;
let OcctError: any;
let OcctErrorCode: any;

beforeAll(async () => {
    const loaded = await loadTestKernel();
    kernel = loaded.kernel;
    const mod = loaded.mod;
    ({ OcctError, OcctErrorCode } = mod);
}, 30_000);

afterEach(() => kernel.releaseAll());
afterAll(() => kernel[Symbol.dispose]());

describe("an OCCT failure with no text", () => {
    it.each([
        ["makeBox", () => kernel.makeBox(0, 1, 1), "Standard_DomainError"],
        ["makeCylinder", () => kernel.makeCylinder(-1, 5), "Standard_ConstructionError"],
        ["makeSphere", () => kernel.makeSphere(-2), "Standard_ConstructionError"],
    ])("names %s and the exception", (operation, call, exception) => {
        let error: any;
        try {
            call();
        } catch (e) {
            error = e;
        }

        expect(error).toBeInstanceOf(OcctError);
        expect(error.operation).toBe(operation);
        expect(error.message).toBe(`${operation}: ${exception}`);
        expect(error.code).toBe(OcctErrorCode.KernelError);
    });

    it("leaves a text that OCCT gives as it is", () => {
        expect(() => kernel.makeCone(0, 0, 5)).toThrow(/^makeCone: cone with two identic radii$/);
    });
});
