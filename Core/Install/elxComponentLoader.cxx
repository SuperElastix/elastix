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

#include "elxComponentLoader.h"
#include "elxSupportedImageTypes.h"
#include "elxInstallFunctions.h"
#include "elxMacro.h"
#include "elxInstallAllComponents.h"

// ITKFactoryRegistration headers:
#ifndef ELX_NO_FILESYSTEM_ACCESS
#  include <itkImageIOFactoryRegisterManager.h>
#  include <itkMeshIOFactoryRegisterManager.h>
#  include <itkTransformIOFactoryRegisterManager.h>
#endif

#include <tuple>

namespace elastix
{

namespace
{
/* Definition of function template, needed in InstallSupportedImageTypes(). InstallSupportedImagesRecursively<N> calls
 * InstallSupportedImagesRecursively<N+1> */
template <ComponentDatabase::IndexType VIndex>
int
InstallSupportedImagesRecursively(const ComponentDatabase::ComponentDescriptionType & name,
                                  ComponentDatabase *                                 componentDatabase)
{
  static_assert(VIndex > 0);
  static_assert(VIndex <= NrOfSupportedImageTypes);

  // ElastixTypedef is defined in elxSupportedImageTypes.h, by means of the elxSupportedImageTypeMacro.
  using ET = ElastixTypedef<VIndex>;
  using ElastixType = typename ET::ElastixType;

  int dummy1 = InstallFunctions<ElastixType>::InstallComponent(name, VIndex, componentDatabase);
  int dummy2 = componentDatabase->SetIndex(
    ET::FixedPixelTypeString, ET::FixedDimension, ET::MovingPixelTypeString, ET::MovingDimension, VIndex);

  if constexpr (ElastixTypedef<VIndex + 1>::IsDefined)
  {
    static_assert(VIndex < NrOfSupportedImageTypes);
    return InstallSupportedImagesRecursively<VIndex + 1>(name, componentDatabase);
  }
  return (dummy1 + dummy2);
}
} // namespace


/**
 * ****************** Constructor ********************************
 */

ComponentLoader::ComponentLoader() = default;


/**
 * ****************** Destructor *********************************
 */

ComponentLoader::~ComponentLoader() = default;


/**
 * *************** InstallSupportedImageTypes ********************
 */
int
ComponentLoader::InstallSupportedImageTypes()
{
  /**
   * Method: A recursive template was defined at the top of this file, that
   * installs support for all combinations of ImageTypes defined in
   * elxSupportedImageTypes.h
   *
   * Result: The VIndices are stored in the elx::ComponentDatabase::IndexMap.
   * The New() functions of ElastixTemplate<> in the
   * elx::ComponentDatabase::CreatorMap, with key "Elastix".
   */

  /** Call class<1>::DO(...) */
  int _InstallDummy_SupportedImageTypes = InstallSupportedImagesRecursively<1>("Elastix", m_ComponentDatabase);

  if (_InstallDummy_SupportedImageTypes == 0)
  {
    m_ImageTypeSupportInstalled = true;
  }

  return _InstallDummy_SupportedImageTypes;

} // end InstallSupportedImageTypes


/**
 * ****************** LoadComponents *****************************
 */

int
ComponentLoader::LoadComponents()
{
#ifndef ELX_NO_FILESYSTEM_ACCESS
  {
    // Retrieve those IOFactoryRegisterManager instances, just to ensure that they are really constructed.
    const volatile auto ioFactoryRegisterManagerInstances =
      std::make_tuple(itk::ImageIOFactoryRegisterManagerInstance,
                      itk::MeshIOFactoryRegisterManagerInstance,
                      itk::TransformIOFactoryRegisterManagerInstance);
    (void)ioFactoryRegisterManagerInstances;
  }
#endif

  /** Generate the mapping between indices and image types */
  if (!m_ImageTypeSupportInstalled)
  {
    if (const int installReturnCode{ this->InstallSupportedImageTypes() }; installReturnCode != 0)
    {
      log::error("ERROR: ImageTypeSupport installation failed. ");
      return installReturnCode;
    }
  } // end if !ImageTypeSupportInstalled

  log::info("Installing all components.");

  /** Fill the component database */
  if (const int installReturnCode{ InstallAllComponents(m_ComponentDatabase) }; installReturnCode != 0)
  {
    log::error("ERROR: Installing of at least one of components failed.");
    return installReturnCode;
  }

  log::info("InstallingComponents was successful.\n");

  return 0;

} // end LoadComponents

} // end namespace elastix
