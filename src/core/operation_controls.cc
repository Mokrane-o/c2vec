#include "core/operation_controls.h"
#include "core/cli_options.h"
#include "utils/codegen_config.h"

void applyOperationFilters() {
    CodegenConfig::setConvFast3x3S1(ConvFast3x3S1);
    CodegenConfig::setConvUnrollBudget(ConvUnrollBudget);
    if (SoftmaxAxis.getNumOccurrences() > 0) CodegenConfig::setSoftmaxAxis(SoftmaxAxis);

    if (DisableAllRVV) {
        CodegenConfig::setConvEnabled(false);
        CodegenConfig::setMatmulEnabled(false);
        CodegenConfig::setElementwiseEnabled(false);
        CodegenConfig::setMaxpoolEnabled(false);
        CodegenConfig::setReluEnabled(false);
        CodegenConfig::setSigmoidEnabled(false);
        CodegenConfig::setSiluEnabled(false);
        CodegenConfig::setReshapeEnabled(false);
        CodegenConfig::setResizeEnabled(false);
        CodegenConfig::setSliceEnabled(false);
        CodegenConfig::setTransposeEnabled(false);
        CodegenConfig::setSoftmaxEnabled(false);
        CodegenConfig::setConcatEnabled(false);
        CodegenConfig::setSplitEnabled(false);

        if (EnableConv.getNumOccurrences() > 0) CodegenConfig::setConvEnabled(EnableConv);
        if (EnableMatmul.getNumOccurrences() > 0) CodegenConfig::setMatmulEnabled(EnableMatmul);
        if (EnableElementwise.getNumOccurrences() > 0) CodegenConfig::setElementwiseEnabled(EnableElementwise);
        if (EnableMaxpool.getNumOccurrences() > 0) CodegenConfig::setMaxpoolEnabled(EnableMaxpool);
        if (EnableRelu.getNumOccurrences() > 0) CodegenConfig::setReluEnabled(EnableRelu);
        if (EnableSigmoid.getNumOccurrences() > 0) CodegenConfig::setSigmoidEnabled(EnableSigmoid);
        if (EnableSilu.getNumOccurrences() > 0) CodegenConfig::setSiluEnabled(EnableSilu);
        if (EnableReshape.getNumOccurrences() > 0) CodegenConfig::setReshapeEnabled(EnableReshape);
        if (EnableResize.getNumOccurrences() > 0) CodegenConfig::setResizeEnabled(EnableResize);
        if (EnableSlice.getNumOccurrences() > 0) CodegenConfig::setSliceEnabled(EnableSlice);
        if (EnableTranspose.getNumOccurrences() > 0) CodegenConfig::setTransposeEnabled(EnableTranspose);
        if (EnableSoftmax.getNumOccurrences() > 0) CodegenConfig::setSoftmaxEnabled(EnableSoftmax);
        if (EnableConcat.getNumOccurrences() > 0) CodegenConfig::setConcatEnabled(EnableConcat);
        if (EnableSplit.getNumOccurrences() > 0) CodegenConfig::setSplitEnabled(EnableSplit);
        return;
    }

    CodegenConfig::setConvEnabled(EnableConv);
    CodegenConfig::setMatmulEnabled(EnableMatmul);
    CodegenConfig::setElementwiseEnabled(EnableElementwise);
    CodegenConfig::setMaxpoolEnabled(EnableMaxpool);
    CodegenConfig::setReluEnabled(EnableRelu);
    CodegenConfig::setSigmoidEnabled(EnableSigmoid);
    CodegenConfig::setSiluEnabled(EnableSilu);
    CodegenConfig::setReshapeEnabled(EnableReshape);
    CodegenConfig::setResizeEnabled(EnableResize);
    CodegenConfig::setSliceEnabled(EnableSlice);
    CodegenConfig::setTransposeEnabled(EnableTranspose);
    CodegenConfig::setSoftmaxEnabled(EnableSoftmax);
    CodegenConfig::setConcatEnabled(EnableConcat);
    CodegenConfig::setSplitEnabled(EnableSplit);
}
