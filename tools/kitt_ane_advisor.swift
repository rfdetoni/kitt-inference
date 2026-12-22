// Optional persistent Core ML advisor. Build on macOS with swiftc -O.
// Only four aggregate numeric features cross stdin, and one bounded byte
// returns to KITT. No model text, token IDs or GPU execution authority.
import CoreML
import Foundation
import Darwin

guard CommandLine.arguments.count == 2 else { exit(2) }
let url = URL(fileURLWithPath: CommandLine.arguments[1])
guard url.pathExtension == "mlmodelc" else { exit(2) }
let configuration = MLModelConfiguration()
if #available(macOS 13.0, *) {
    configuration.computeUnits = .cpuAndNeuralEngine
} else {
    exit(2)
}
guard let model = try? MLModel(contentsOf: url, configuration: configuration),
      let description = model.modelDescription.inputDescriptionsByName["features"],
      description.type == .multiArray,
      description.multiArrayConstraint?.shape.map({ $0.intValue }) == [4],
      let outputDescription = model.modelDescription.outputDescriptionsByName["depth"],
      outputDescription.type == .multiArray,
      outputDescription.multiArrayConstraint?.shape.map({ $0.intValue }) == [1]
else { exit(2) }

func reply(_ byte: UInt8) {
    FileHandle.standardOutput.write(Data([byte]))
}

while let line = readLine() {
    let fields = line.split(separator: " ")
    guard fields.count == 4 else { reply(255); continue }
    let values = fields.compactMap { Double($0) }
    guard values.count == 4,
          values.allSatisfy({ $0.isFinite && $0 >= 0 && $0 <= 1 }),
          let input = try? MLMultiArray(shape: [4], dataType: .float32)
    else { reply(255); continue }
    var pressureCap = 16
    switch ProcessInfo.processInfo.thermalState {
    case .critical: pressureCap = 1
    case .serious: pressureCap = 2
    default: break
    }
    if #available(macOS 12.0, *), ProcessInfo.processInfo.isLowPowerModeEnabled {
        pressureCap = min(pressureCap, 2)
    }
    for i in 0..<4 { input[i] = NSNumber(value: values[i]) }
    // Feed Apple OS pressure into the policy as well as enforcing the ceiling.
    input[3] = NSNumber(value: max(values[3], 1.0 - Double(pressureCap) / 16.0))
    guard let provider = try? MLDictionaryFeatureProvider(dictionary: ["features": MLFeatureValue(multiArray: input)]),
          let result = try? model.prediction(from: provider),
          let output = result.featureValue(for: "depth")?.multiArrayValue,
          output.count == 1,
          output[0].doubleValue.isFinite
    else { reply(pressureCap < 16 ? UInt8(pressureCap) : 255); continue }
    let suggested = Int(max(0, min(16, output[0].doubleValue)).rounded(.down))
    reply(UInt8(min(suggested, pressureCap)))
}
