import Foundation
import MLX
import SDXLEngine

let args = CommandLine.arguments
let work = URL(fileURLWithPath: args[1])
let tag = args[2]
let tokenizer = work.appending(path:"tokenizer")
let vae = work.appending(path:"vae.safetensors")
let turbo = work.appending(path:"turbo.safetensors")
let textURL = work.appending(path:"conditioning.safetensors")
let jobs: [(String,UInt64,String)] = [
    ("fox",12842,"A red fox sitting on a mossy stone in a misty pine forest, looking at the camera. Soft morning light, fine fur, natural wildlife photography."),
    ("tram",7263,"An old yellow tram crossing a rain-soaked street in Lisbon, blue tiled facades, reflections in the road. Warm evening light, 35mm street photography."),
    ("portrait",16028,"Close photographic portrait of a smiling 55 year old woman in a teal wool sweater standing in a greenhouse. Silver curls, freckles and natural skin texture, soft side light, shallow depth of field, candid editorial photograph."),
    ("harbor",43121,"A wide cinematic photograph of a tiny fishing harbor in the north of Scotland in late summer. On the left, a red wooden boat is tied to a stone pier with a thick coil of weathered rope. On the right, a white lighthouse stands on a rocky breakwater. A few gulls circle overhead. Low golden sunlight catches the ripples on the surface of the water. Dark clouds above the distant hills. Natural colors, fine detail, shot on film.")
]
func now() -> Double { ProcessInfo.processInfo.systemUptime }
Memory.cacheLimit = 1 << 30
func physFootprint() -> Int {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    return kr == KERN_SUCCESS ? Int(info.phys_footprint) : 0
}

final class PeakMonitor: @unchecked Sendable {
    private let lock = NSLock()
    private var peak = 0
    private var jobPeak = 0
    func beginJob() {
        lock.lock(); defer { lock.unlock() }
        jobPeak = physFootprint()
    }

    func jobHighWaterMark() -> Int {
        lock.lock(); defer { lock.unlock() }
        return max(jobPeak, physFootprint())
    }
    init() {
        let t = Thread { [self] in
            while true {
                let f = physFootprint()
                lock.lock(); peak = max(peak, f); jobPeak = max(jobPeak, f); lock.unlock()
                Thread.sleep(forTimeInterval: 0.05)
            }
        }
        t.name = "peak-monitor"
        t.start()
    }
    /// Returns the peak since the last call and starts a new window.
    func take() -> Int {
        lock.lock(); defer { lock.unlock() }
        let p = max(peak, physFootprint())
        jobPeak = max(jobPeak, p)
        peak = physFootprint()
        return p
    }
}

if tag == "text" {
    let encoder = try Qwen21TextEncoder(weights:work.appending(path:"encoder.safetensors"),tokenizerDir:tokenizer)
    var texts = [String:MLXArray]()
    for (name,_,prompt) in jobs {
        let c = encoder.encode(prompt)
        eval(c)
        precondition(abs(c).max().item(Float.self).isFinite)
        texts[name] = c
        print(name,c.shape)
        fflush(stdout)
    }
    try save(arrays:texts,url:textURL)
    exit(0)
}

let peakMonitor = PeakMonitor()
let sigmas: [Float] = [1, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0]

print("config", tag, AneConfig.fraction, AneConfig.downFraction, Int8GPU.supported)
precondition(Int8GPU.supported && !AneConfig.enabled)
fflush(stdout)
peakMonitor.beginJob()
let contexts = try loadArrays(url:textURL)
eval(Array(contexts.values))
let start = now()
let merged = tag.hasPrefix("C") || tag.hasPrefix("D")
let file = !merged ? "model" : tag.hasPrefix("C") ? "merged-bf16" : "merged-int8"
let model = try Qwen21Model(transformer:work.appending(path:file+".safetensors"),textEncoder:nil,vae:vae,tokenizerDir:tokenizer)
let loadTime = now()-start
precondition((model.mergedSpeedPatch == "qwen-turbo-r128") == merged)
if !merged {
    let result = try model.setLoRAs([LoRASpec(path:turbo.path,strength:1)])
    print("LoRA", result.applied,result.unmatched)
    precondition(result.applied==224 && result.unmatched==0)
}
print("ready",tag,loadTime,now()-start,peakMonitor.take(),physFootprint())
fflush(stdout)
let sequence = args.dropFirst(3)
for (i,id) in sequence.enumerated() {
    let (name,seed,_) = jobs.first{$0.0==id}!
    var o = SampleOptions()
    o.sampler="euler";o.scheduler="simple";o.cfg=1;o.steps=8;o.seed=i==0 ? 12841 : seed
    _ = peakMonitor.take()
    let count = AneSplit.stats[3]
    let t = now()
    let x = try FlowSampler.sample(model,positive:contexts[name]!,negative:nil,width:1024,height:1024,batch:1,options:o,progress:{_,_ in true},sigmasOverride:sigmas)
    eval(x)
    let seconds = now()-t
    let calls=Int(AneSplit.stats[3]-count)
    print("ANE",tag,name,calls)
    fflush(stdout)
    precondition(calls == (AneConfig.enabled ? 32 * 4 * 8 : 0))
    precondition(abs(x).max().item(Float.self).isFinite)
    let samplePeak = peakMonitor.take()
    let t1=now()
    let image = try model.decode(x)
    eval(image.pixels)
    print(i == 0 ? "warmup" : "run", tag,name,o.seed,seconds,now()-t1,samplePeak,peakMonitor.take(),physFootprint(),peakMonitor.jobHighWaterMark())
    fflush(stdout)
    if i>0 {
        let file = work.appending(path:tag+"-"+name)
        try save(arrays:["latent":x],url:file.appendingPathExtension("safetensors"))
        try PNGWriter.png(image,index:0,text:[:]).write(to:file.appendingPathExtension("png"))
    }
}
