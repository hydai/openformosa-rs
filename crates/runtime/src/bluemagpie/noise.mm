#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

static id<MTLCommandQueue> queue() {
    static id<MTLCommandQueue> q = [MTLCreateSystemDefaultDevice() newCommandQueue];
    return q;
}

API_AVAILABLE(macos(15.0))
static id<MTLComputePipelineState> compile(const char *source) {
    id<MTLDevice> device = queue().device;
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeSafe;
    opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    NSError *error = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:@(source) options:opts error:&error];
    id<MTLFunction> f = [lib newFunctionWithName:@"v1_normal"];
    return f ? [device newComputePipelineStateWithFunction:f error:nullptr] : nil;
}

API_AVAILABLE(macos(15.0))
static bool draw_patches(const char *source, uint32_t seed, float *out, size_t count) {
    static id<MTLComputePipelineState> pipeline = compile(source);
    if (!pipeline) return false;
    id<MTLBuffer> data = [queue().device newBufferWithLength:count * sizeof(float)
                                                  options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cmd = [queue() commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!data || !enc) return false;
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:data offset:0 atIndex:0];
    [enc setBytes:&seed length:sizeof(seed) atIndex:1];
    [enc dispatchThreads:MTLSizeMake(count / 4, 1, 1)
   threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return false;
    memcpy(out, data.contents, count * sizeof(float));
    return true;
}

extern "C" bool magpie_v1_normal(const char *source, uint32_t seed, float *out, size_t count) {
    @autoreleasepool {
        @try {
            if (@available(macOS 15.0, *)) {
                return draw_patches(source, seed, out, count);
            }
            return false;
        } @catch (NSException *) {
            return false;
        }
    }
}

// The V2 reference uses a fresh seven-word MPSGraph state for each
// tensor. Keep only the graphs for the speaker and most recent Flow
// length, never the values or state of an earlier request.
struct API_AVAILABLE(macos(15.0)) NormalGraph {
    MPSGraph *graph;
    MPSGraphTensor *state, *samples;
    size_t count;

    bool run(const uint32_t *words, float *out, size_t n) {
        if (!samples || count != n) {
            samples = nil;
            graph = [MPSGraph new];
            state = [graph placeholderWithShape:@[@7] dataType:MPSDataTypeInt32 name:nil];
            MPSGraphRandomOpDescriptor *d = [MPSGraphRandomOpDescriptor
                descriptorWithDistribution:MPSGraphRandomDistributionNormal dataType:MPSDataTypeFloat32];
            d.mean = 0;
            d.standardDeviation = 1;
            samples = [graph randomTensorWithShape:@[@(n)] descriptor:d stateTensor:state name:nil][0];
            if (!samples) return false;
            count = n;
        }
        id<MTLBuffer> buf = [queue().device newBufferWithBytes:words length:7 * sizeof(uint32_t)
                                                       options:MTLResourceStorageModeShared];
        if (!buf) return false;
        MPSGraphTensorData *input = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:buf shape:@[@7] dataType:MPSDataTypeInt32];
        auto values = [graph runWithMTLCommandQueue:queue() feeds:@{state: input}
                                      targetTensors:@[samples] targetOperations:nil];
        MPSNDArray *data = [values[samples] mpsndarray];
        if (data.numberOfDimensions != 1 || [data lengthOfDimension:0] != n) return false;
        [data readBytes:out strideBytes:nil];
        return true;
    }
};

extern "C" bool magpie_v2_normal(const uint32_t *words, float *out, size_t count) {
    @autoreleasepool {
        @try {
            if (@available(macOS 15.0, *)) {
                if (!queue()) return false;
                static NormalGraph speaker{}, flow{};
                @synchronized (queue()) {
                    return (count == 192 ? speaker : flow).run(words, out, count);
                }
            }
            return false;
        } @catch (NSException *) {
            return false;
        }
    }
}
