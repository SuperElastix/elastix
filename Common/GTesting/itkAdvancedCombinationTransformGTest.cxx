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
#include "itkAdvancedCombinationTransform.h"
#include "itkAdvancedMatrixOffsetTransformBase.h"

#include <gtest/gtest.h>

#include <random>

namespace
{
using BSplineTransformType = itk::AdvancedBSplineDeformableTransform<double, 3, 3>;
using CombinationTransformType = itk::AdvancedCombinationTransform<double, 3>;
using SpatialHessianType = CombinationTransformType::SpatialHessianType;

auto
CreateBSplineTransform(const unsigned int seed)
{
  const auto transform = BSplineTransformType::New();
  transform->SetGridRegion(BSplineTransformType::RegionType(BSplineTransformType::RegionType::SizeType::Filled(10)));

  std::mt19937                         randomNumberEngine{ seed };
  std::uniform_real_distribution<>     randomNumberDistribution{ -0.3, 0.3 };
  BSplineTransformType::ParametersType parameters(transform->GetNumberOfParameters());
  for (double & parameter : parameters)
  {
    parameter = randomNumberDistribution(randomNumberEngine);
  }
  transform->SetParametersByValue(parameters);
  return transform;
}


// Expects the Jacobian of the spatial Hessian of the composition of a transform and a B-spline to be the derivative
// of its spatial Hessian to the parameters. A B-spline is linear in them, so a difference is that derivative.
void
ExpectJacobianOfSpatialHessianIsDerivativeOfSpatialHessian(CombinationTransformType::InitialTransformType & initial)
{
  const auto current = CreateBSplineTransform(1);
  const auto combination = CombinationTransformType::New();
  combination->SetInitialTransform(&initial);
  combination->SetCurrentTransform(current);
  combination->SetUseComposition(true);

  const auto         point = itk::MakePoint(4.3, 5.1, 3.7);
  SpatialHessianType spatialHessian;
  combination->GetSpatialHessian(point, spatialHessian);

  CombinationTransformType::JacobianOfSpatialHessianType jacobians[2];
  CombinationTransformType::NonZeroJacobianIndicesType   nonZeroJacobianIndices;
  SpatialHessianType                                     spatialHessianWithJacobian;
  combination->GetJacobianOfSpatialHessian(point, jacobians[0], nonZeroJacobianIndices);
  combination->GetJacobianOfSpatialHessian(point, spatialHessianWithJacobian, jacobians[1], nonZeroJacobianIndices);

  ASSERT_EQ(nonZeroJacobianIndices.size(), current->GetNumberOfNonZeroJacobianIndices());
  const BSplineTransformType::ParametersType parameters = current->GetParameters();

  double sumOfDerivativeNorms = 0.0;
  for (size_t i = 0; i < nonZeroJacobianIndices.size(); ++i)
  {
    BSplineTransformType::ParametersType shiftedParameters = parameters;
    shiftedParameters[nonZeroJacobianIndices[i]] += 1.0;
    current->SetParametersByValue(shiftedParameters);
    SpatialHessianType shiftedSpatialHessian;
    combination->GetSpatialHessian(point, shiftedSpatialHessian);
    current->SetParametersByValue(parameters);

    for (unsigned int dim = 0; dim < 3; ++dim)
    {
      const auto derivative = (shiftedSpatialHessian[dim] - spatialHessian[dim]).GetVnlMatrix();
      sumOfDerivativeNorms += derivative.frobenius_norm();
      for (const auto & jacobian : jacobians)
      {
        EXPECT_LT((jacobian[i][dim].GetVnlMatrix() - derivative).frobenius_norm(), 1e-12);
      }
      EXPECT_LT((spatialHessianWithJacobian[dim] - spatialHessian[dim]).GetVnlMatrix().frobenius_norm(), 1e-12);
    }
  }
  EXPECT_GT(sumOfDerivativeNorms, 1.0);
}
} // namespace


// An affine initial transform has no spatial Hessian of its own.
TEST(AdvancedCombinationTransform, JacobianOfSpatialHessianUnderCompositionWithAffineTransform)
{
  using AffineTransformType = itk::AdvancedMatrixOffsetTransformBase<double, 3, 3>;

  const auto                      affineTransform = AffineTransformType::New();
  AffineTransformType::MatrixType matrix;
  matrix.SetIdentity();
  matrix(0, 1) = 0.05;
  matrix(1, 0) = -0.04;
  matrix(2, 2) = 1.02;
  affineTransform->SetMatrix(matrix);
  affineTransform->SetTranslation(itk::MakeVector(0.2, -0.1, 0.15));

  ExpectJacobianOfSpatialHessianIsDerivativeOfSpatialHessian(*affineTransform);
}


TEST(AdvancedCombinationTransform, JacobianOfSpatialHessianUnderCompositionWithBSplineTransform)
{
  ExpectJacobianOfSpatialHessianIsDerivativeOfSpatialHessian(*CreateBSplineTransform(2));
}
