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
  ASSERT_FALSE(jacobian.is_zero());

  transform->GetJacobian(
    itk::MakeFilled<typename TypeParam::InputPointType>(offTheGrid), jacobian, nonZeroJacobianIndices);
  const typename TypeParam::JacobianType zeroFilledJacobian(
    TypeParam::SpaceDimension, transform->GetNumberOfNonZeroJacobianIndices(), 0.0);
  EXPECT_EQ(jacobian, zeroFilledJacobian);
}


// Tests that the Jacobian of a point inside the grid does not depend on the values of the Jacobian passed in.
TYPED_TEST(BSplineTransform, GetJacobianInsideTheGridIgnoresTheJacobianPassedIn)
{
  const auto transform = CreateTransformOnTenByTenByTenGrid<TypeParam>();
  const auto pointInsideTheGrid = itk::MakeFilled<typename TypeParam::InputPointType>(insideTheGrid);

  typename TypeParam::NonZeroJacobianIndicesType nonZeroJacobianIndices;

  typename TypeParam::JacobianType jacobian1(
    TypeParam::SpaceDimension, transform->GetNumberOfNonZeroJacobianIndices(), 1.0);
  transform->GetJacobian(pointInsideTheGrid, jacobian1, nonZeroJacobianIndices);

  typename TypeParam::JacobianType jacobian2(
    TypeParam::SpaceDimension, transform->GetNumberOfNonZeroJacobianIndices(), 2.0);
  transform->GetJacobian(pointInsideTheGrid, jacobian2, nonZeroJacobianIndices);

  EXPECT_EQ(jacobian1, jacobian2);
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
  ASSERT_FALSE(imageJacobian.is_zero());

  transform->EvaluateJacobianWithImageGradientProduct(
    itk::MakeFilled<typename TypeParam::InputPointType>(offTheGrid), gradient, imageJacobian, nonZeroJacobianIndices);
  const typename TypeParam::DerivativeType zeroFilledImageJacobian(transform->GetNumberOfNonZeroJacobianIndices(), 0.0);
  EXPECT_EQ(imageJacobian, zeroFilledImageJacobian);
}
