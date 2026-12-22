set(ELX_COMMON_GTEST_SOURCES
  ../../Core/Main/GTesting/elxCoreMainGTestUtilities.h
  ../../Core/Main/GTesting/elxCoreMainGTestUtilities.cxx
  elxConversionGTest.cxx
  elxDefaultConstructGTest.cxx
  elxElastixMainGTest.cxx
  elxGTestUtilities.h
  elxResampleInterpolatorGTest.cxx
  elxResamplerGTest.cxx
  elxTransformIOGTest.cxx
  itkAdvancedImageToImageMetricGTest.cxx
  itkAdvancedMeanSquaresImageToImageMetricGTest.cxx
  itkCombinationImageToImageMetricGTest.cxx
  itkComputeImageExtremaFilterGTest.cxx
  itkCorrespondingPointsEuclideanDistancePointMetricGTest.cxx
  itkGridScheduleComputerGTest.cxx
  itkImageFileCastWriterGTest.cxx
  itkImageFullSamplerGTest.cxx
  itkImageGridSamplerGTest.cxx
  itkImageRandomCoordinateSamplerGTest.cxx
  itkImageRandomSamplerGTest.cxx
  itkImageRandomSamplerSparseMaskGTest.cxx
  itkImageSamplerGTest.cxx
  itkParameterMapInterfaceTest.cxx
  itkParzenWindowHistogramImageToImageMetricGTest.cxx
)

if(USE_ImpactMetric)
  list(APPEND ELX_COMMON_GTEST_SOURCES elxImpactMetricGTest.cxx)
endif()

add_executable(CommonGTest ${ELX_COMMON_GTEST_SOURCES})

target_compile_definitions(CommonGTest PRIVATE
  _USE_MATH_DEFINES # For M_PI.
  ELX_CMAKE_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
  ELX_CMAKE_CURRENT_BINARY_DIR="${CMAKE_CURRENT_BINARY_DIR}"
)

if (ITK_VERSION VERSION_LESS_EQUAL 5.4.6)
  target_link_libraries(CommonGTest PUBLIC
    GTest::GTest
    GTest::Main
    ${ELASTIX_ITK_EXECUTABLE_LIBRARIES}
    elastix_lib
  )
else()
  target_link_libraries(CommonGTest PUBLIC
    GTest::gtest
    GTest::gtest_main
    ${ELASTIX_ITK_EXECUTABLE_LIBRARIES}
    elastix_lib
  )
endif()

if(USE_ImpactMetric)
  find_package(Torch REQUIRED)
  target_link_libraries(CommonGTest PUBLIC "${TORCH_LIBRARIES}")
  target_include_directories(CommonGTest PRIVATE ${ITKIMPACT_INCLUDE_DIR})
endif()

target_include_directories(CommonGTest PRIVATE
  ${elastix_SOURCE_DIR}/Components/Metrics
  ${elastix_SOURCE_DIR}/Components/Registrations
  ${elastix_SOURCE_DIR}/Components/ResampleInterpolators
  ${elastix_SOURCE_DIR}/Components/Resamplers
  ${elastix_SOURCE_DIR}/Components/Transforms
)

add_test(NAME CommonGTest_test COMMAND CommonGTest)
