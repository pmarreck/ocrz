// Developer tool (macOS only, not shipped): reads text lines with Apple's
// Vision framework, the recognizer behind Live Text on iOS and macOS, as a
// comparison baseline for ocrz.
//
// Usage: apple-vision [--no-correction] [--languages fr-FR,de-DE,en-US] < paths
// Reads one image path per line on stdin (PNG, JPEG, TIFF and other ImageIO
// formats) and prints, per image, "path<TAB>text" with the recognized
// observations joined by spaces, top to bottom. Uses the accurate
// recognition level; --no-correction turns off Vision's language correction.
// Build: swiftc -O tools/apple_vision.swift -o apple-vision
import Foundation
import ImageIO
import Vision

var correction = true
var languages = ["fr-FR", "de-DE", "en-US"]
var arguments = CommandLine.arguments.dropFirst()
while let flag = arguments.popFirst() {
	switch flag {
	case "--no-correction": correction = false
	case "--languages":
		guard let value = arguments.popFirst() else { fatalError("--languages needs a value") }
		languages = value.split(separator: ",").map(String.init)
	default:
		FileHandle.standardError.write("usage: apple-vision [--no-correction] [--languages a,b] < paths\n".data(using: .utf8)!)
		exit(2)
	}
}

/// Recognized text of one image, observations ordered top to bottom then
/// left to right (Vision's coordinates put the origin at the bottom left).
func read(_ path: String) -> String {
	let url = URL(fileURLWithPath: path) as CFURL
	guard let source = CGImageSourceCreateWithURL(url, nil),
		let image = CGImageSourceCreateImageAtIndex(source, 0, nil)
	else { return "" }
	let request = VNRecognizeTextRequest()
	request.recognitionLevel = .accurate
	request.usesLanguageCorrection = correction
	request.recognitionLanguages = languages
	let handler = VNImageRequestHandler(cgImage: image, options: [:])
	do { try handler.perform([request]) } catch { return "" }
	let observations = (request.results ?? []).sorted {
		abs($0.boundingBox.midY - $1.boundingBox.midY) > 0.02 ? $0.boundingBox.midY > $1.boundingBox.midY : $0.boundingBox.minX < $1.boundingBox.minX
	}
	return observations.compactMap { $0.topCandidates(1).first?.string }.joined(separator: " ")
}

while let line = readLine() {
	let path = line.trimmingCharacters(in: .whitespaces)
	if path.isEmpty { continue }
	let text = read(path).replacingOccurrences(of: "\t", with: " ").replacingOccurrences(of: "\n", with: " ")
	print("\(path)\t\(text)")
}
