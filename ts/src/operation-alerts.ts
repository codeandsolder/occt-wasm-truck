import { SHAPE_TYPES, type AlertSeverity, type OperationAlert } from "./types.js";

const SEVERITIES: readonly AlertSeverity[] = ["trace", "info", "warning", "alarm", "failure"];

/** Decode the complete per-operation report while its result buffer is owned. */
export function decodeOperationAlerts(data: number[]): OperationAlert[] {
    const alerts: OperationAlert[] = [];
    let cursor = 0;
    const take = (): number => {
        const value = data[cursor++];
        if (value === undefined || !Number.isSafeInteger(value) || value < 0) {
            throw new Error("invalid OCCT operation alert record");
        }
        return value;
    };
    while (cursor < data.length) {
        const severity = SEVERITIES[take()];
        const nameLength = take();
        const referenceCount = take();
        if (!severity || nameLength === 0 || nameLength + 3 * referenceCount > data.length - cursor) {
            throw new Error("invalid OCCT operation alert record");
        }
        const bytes = new Uint8Array(nameLength);
        for (let i = 0; i < nameLength; ++i) {
            const byte = take();
            if (byte > 255) throw new Error("invalid OCCT operation alert class name");
            bytes[i] = byte;
        }
        const code = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
        const affectedInputs: OperationAlert["affectedInputs"] = [];
        for (let i = 0; i < referenceCount; ++i) {
            const input = take();
            const kind = SHAPE_TYPES[take()];
            const position = take();
            if (!kind || kind === "shape") throw new Error("invalid OCCT operation alert shape kind");
            affectedInputs.push({ input, kind, position });
        }
        alerts.push({ severity, code, affectedInputs });
    }
    return alerts;
}
