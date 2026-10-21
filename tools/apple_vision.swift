// Developer tool (macOS only, not shipped): reads text lines with Apple's
// Vision framework, the recognizer behind Live Text on iOS and macOS, as a
// comparison baseline for ocrz.
//
// Usage: apple-vision [--no-correction] [--languages fr-FR,de-DE,en-US] < paths
// Reads one image path per line on stdin (PNG, JPEG, TIFF and other ImageIO
// formats) and prints, per image, "path<TAB>text": the recognized lines in
// Vision's order, each line break written as a backslash and n. Uses the accurate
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

/// Recognized text of one image, observations in the order Vision returns
/// them (its reading order). An earlier version re-sorted them by position
/// with a tolerance, which is not a consistent ordering and interleaved lines.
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
	return (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }.joined(separator: "\n")
}

while let line = readLine() {
	let path = line.trimmingCharacters(in: .whitespaces)
	if path.isEmpty { continue }
	// One TSV row per image: tabs become spaces, line breaks a backslash and n.
	let text = read(path).replacingOccurrences(of: "\t", with: " ").replacingOccurrences(of: "\n", with: "\\n")
	print("\(path)\t\(text)")
}
