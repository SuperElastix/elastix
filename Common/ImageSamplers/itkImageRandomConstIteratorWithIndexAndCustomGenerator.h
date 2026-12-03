/*=========================================================================
 *
 *  Copyright NumFOCUS
 *
 *  Licensed under the Apache License, Version 2.0 (the "License");
 *  you may not use this file except in compliance with the License.
 *  You may obtain a copy of the License at
 *
 *         https://www.apache.org/licenses/LICENSE-2.0.txt
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 *
 *=========================================================================*/
#ifndef itkImageRandomConstIteratorWithIndexAndCustomGenerator_h
#define itkImageRandomConstIteratorWithIndexAndCustomGenerator_h

#include "itkImageConstIteratorWithIndex.h"
#include "itkMersenneTwisterRandomVariateGenerator.h"

namespace itk
{
/** \class ImageRandomConstIteratorWithIndexAndCustomGenerator
 * Simplified version of ITK's ImageRandomConstIteratorWithIndex, that allows to use a custom random number generator.
 * Adjusted, but originally based on code from ITK 5.4.5.
 */
template <typename TImage>
class ImageRandomConstIteratorWithIndexAndCustomGenerator : public ImageConstIteratorWithIndex<TImage>
{
public:
  /** Standard class type aliases. */
  using Self = ImageRandomConstIteratorWithIndexAndCustomGenerator;
  using Superclass = ImageConstIteratorWithIndex<TImage>;

  /** Constructor establishes an iterator to walk a particular image and a particular region of that image. */
  ImageRandomConstIteratorWithIndexAndCustomGenerator(const TImage *                                      ptr,
                                                      const typename TImage::RegionType &                 region,
                                                      Statistics::MersenneTwisterRandomVariateGenerator & generator)
    : Superclass(ptr, region)
    , m_Generator{ generator }
    , m_NumberOfPixelsInRegion{ region.GetNumberOfPixels() }
  {}

  /** Move an iterator to the beginning of the region. */
  void
  GoToBegin()
  {
    this->RandomJump();
    m_NumberOfSamplesDone = 0L;
  }

  /** Is the iterator at the end of the region? */
  bool
  IsAtEnd() const
  {
    return (m_NumberOfSamplesDone >= m_NumberOfSamplesRequested);
  }

  /** Increment (prefix) the selected dimension.
   * No bounds checking is performed. \sa GetIndex \sa operator-- */
  Self &
  operator++()
  {
    this->RandomJump();
    ++m_NumberOfSamplesDone;
    return *this;
  }

  /** Set/Get number of random samples to extract from the image region. */
  void
  SetNumberOfSamples(SizeValueType number)
  {
    m_NumberOfSamplesRequested = number;
  }

private:
  /** Execute a random jump. */
  void
  RandomJump()
  {
    using PositionValueType = IndexValueType;

    auto position = static_cast<PositionValueType>(
      m_Generator.GetVariateWithOpenRange(static_cast<double>(m_NumberOfPixelsInRegion) - 0.5));

    const typename TImage::SizeType regionSize = this->m_Region.GetSize();

    for (unsigned int dim = 0; dim < TImage::ImageDimension; ++dim)
    {
      const SizeValueType     sizeInThisDimension = regionSize[dim];
      const PositionValueType residual = position % sizeInThisDimension;
      this->m_PositionIndex[dim] = residual + this->m_BeginIndex[dim];
      position -= residual;
      position /= sizeInThisDimension;
    }

    this->m_Position = this->m_Image->GetBufferPointer() + this->m_Image->ComputeOffset(this->m_PositionIndex);
  }


  Statistics::MersenneTwisterRandomVariateGenerator & m_Generator;
  SizeValueType                                       m_NumberOfSamplesRequested{};
  SizeValueType                                       m_NumberOfSamplesDone{};
  SizeValueType                                       m_NumberOfPixelsInRegion{};
};

} // end namespace itk

#endif
