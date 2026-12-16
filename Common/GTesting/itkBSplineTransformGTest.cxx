/*=========================================================================
 *
 *  Copyright UMC Utrecht and contributors
 *
 *  Licensed under the Apache License, Version 2.0 (the "License");
 *  you may not use this file except in compliance with the License.
 *  You may obtain a copy of the License at
 *
 *        http://www.apache.org/licenses/LICENSE-2.0.txt
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 *
 *=========================================================================*/

#include "itkAdvancedBSplineDeformableTransform.h"
#include "itkRecursiveBSplineTransform.h"

#include <gtest/gtest.h>

namespace
{
template <typename TTransform>
class BSplineTransform : public ::testing::Test
{};

using TransformTypes =
  ::testing::Types<itk::AdvancedBSplineDeformableTransform<double, 3, 3>, itk::RecursiveBSplineTransform<double, 3, 3>>;
TYPED_TEST_SUITE(BSplineTransform, TransformTypes);


template <typename TTransform>
auto
CreateTransformOnTenByTenByTenGrid()
{
  const auto transform = TTransform::New();
  transform->SetGridRegion(typename TTransform::RegionType(TTransform::RegionType::SizeType::Filled(10)));
  transform->SetParameters(typename TTransform::ParametersType(transform->GetNumberOfParameters(), 0.0));
  return transform;
}

constexpr double insideTheGrid{ 4.3 };
constexpr double offTheGrid{ -50.0 };

} // namespace


// Tests that the Jacobian of a point off the grid is zero, also when the Jacobian passed in is that of a point
// inside the grid, as when a caller reuses it for each sample.
TYPED_TEST(BSplineTransform, GetJacobianIsZeroOffTheGrid)
{
  const auto transform = CreateTransformOnTenByTenByTenGrid<TypeParam>();

  typename TypeParam::JacobianType               jacobian;
  typename TypeParam::NonZeroJacobianIndicesType nonZeroJacobianIndices;

  transform->GetJacobian(
    itk::MakeFilled<typename TypeParam::InputPointType>(insideTheGrid), jacobian, nonZeroJacobianIndices);
  ASSERT_GT(jacobian.frobenius_norm(), 0.0);

  transform->GetJacobian(
    itk::MakeFilled<typename TypeParam::InputPointType>(offTheGrid), jacobian, nonZeroJacobianIndices);
  EXPECT_EQ(jacobian.frobenius_norm(), 0.0);
}


TYPED_TEST(BSplineTransform, EvaluateJacobianWithImageGradientProductIsZeroOffTheGrid)
{
  const auto transform = CreateTransformOnTenByTenByTenGrid<TypeParam>();
  const auto gradient = itk::MakeFilled<typename TypeParam::MovingImageGradientType>(1.0);

  typename TypeParam::DerivativeType             imageJacobian(transform->GetNumberOfNonZeroJacobianIndices());
  typename TypeParam::NonZeroJacobianIndicesType nonZeroJacobianIndices;

  transform->EvaluateJacobianWithImageGradientProduct(
    itk::MakeFilled<typename TypeParam::InputPointType>(insideTheGrid),
    gradient,
    imageJacobian,
    nonZeroJacobianIndices);
  ASSERT_GT(imageJacobian.two_norm(), 0.0);

  transform->EvaluateJacobianWithImageGradientProduct(
    itk::MakeFilled<typename TypeParam::InputPointType>(offTheGrid), gradient, imageJacobian, nonZeroJacobianIndices);
  EXPECT_EQ(imageJacobian.two_norm(), 0.0);
}
