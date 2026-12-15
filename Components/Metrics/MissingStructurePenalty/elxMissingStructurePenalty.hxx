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
#ifndef elxMissingStructurePenalty_hxx
#define elxMissingStructurePenalty_hxx

#include "elxMissingStructurePenalty.h"
#include "itkTimeProbe.h"

#ifndef ELX_NO_FILESYSTEM_ACCESS
#  include "itkMeshFileReader.h"
#  include "itkMeshFileWriter.h"
#endif

namespace elastix
{

/**
 * ******************* Constructor *******************
 */

template <typename TElastix>
MissingStructurePenalty<TElastix>::MissingStructurePenalty()
{
  this->m_NumberOfMeshes = 0;
}


/**
 * ******************* Initialize ***********************
 */

template <typename TElastix>
void
MissingStructurePenalty<TElastix>::Initialize()
{
  itk::TimeProbe timer;
  timer.Start();
  this->Superclass1::Initialize();
  timer.Stop();
  this->GetLogger().info(std::ostringstream{} << "Initialization of MissingStructurePenalty metric took: "
                                              << static_cast<std::int64_t>(timer.GetMean() * 1000) << " ms.");
} // end Initialize()


/**
 * ***************** BeforeAllBase ***********************
 */

template <typename TElastix>
int
MissingStructurePenalty<TElastix>::BeforeAllBase()
{
  this->Superclass2::BeforeAllBase();

  /** Check if the current configuration uses this metric. */
  unsigned int count = 0;
  for (unsigned int i = 0; i < this->m_Configuration->CountNumberOfParameterEntries("Metric"); ++i)
  {
    std::string metricName = "";
    this->m_Configuration->ReadParameter(metricName, "Metric", i);
    if (metricName == "MissingStructurePenalty")
    {
      ++count;
    }
  }
  if (count == 0)
  {
    return 0;
  }

  // if ( count == 1 )
  //{
  //  /** Check for appearance of "-fmesh". */

  //  check = this->m_Configuration->GetCommandLineArgument( fmeshArgument );
  //  if ( check.empty() )
  //  {
  //  this->GetLogger().info(std::ostringstream{}  << "-fmesh       " << check);
  //  m_NumberOfMeshes = 1;
  //  return 0;
  //  }
  //}

  std::string componentLabel(this->GetComponentLabel());
  std::string metricNumber = componentLabel.substr(6, 2); // strip "Metric" keep number

  /** Check Command line options and print them to the log file. */
  this->GetLogger().info(std::ostringstream{} << "Command line options from MissingStructurePenalty (" << componentLabel
                                              << "):");

  this->m_NumberOfMeshes = 0;

  for (char ch = 'A'; ch <= 'Z'; ++ch)
  {
    std::ostringstream fmeshArgument("-fmesh", std::ios_base::ate);
    fmeshArgument << ch << metricNumber;

    if (const std::string commandLineArgument = this->m_Configuration->GetCommandLineArgument(fmeshArgument.str());
        commandLineArgument.empty())
    {
      break;
    }
    else
    {
      this->GetLogger().info(fmeshArgument.str() + "\t" + commandLineArgument);
      this->m_NumberOfMeshes++;
    }
  }
  /** Return a value. */
  return 0;

} // end BeforeAllBase()


/**
 * ***************** BeforeRegistration ***********************
 */

template <typename TElastix>
void
MissingStructurePenalty<TElastix>::BeforeRegistration()
{
  std::string componentLabel(this->GetComponentLabel());
  std::string metricNumber = componentLabel.substr(6, 2); // strip "Metric" keep number

  this->GetLogger().info(std::ostringstream{} << "MissingStructurePenalty" << metricNumber << " BeforeRegistration ");

  FixedMeshContainerPointer meshPointerContainer = FixedMeshContainerType::New();
  meshPointerContainer->Reserve(this->m_NumberOfMeshes);
  // meshPointerContainer->CreateIndex(this->m_NumberOfMeshes-1);
  unsigned int meshNumber;
  char         ch;
  for (meshNumber = 0, ch = 'A'; meshNumber < this->m_NumberOfMeshes; ++meshNumber, ++ch)
  {
    std::ostringstream fmeshArgument("-fmesh", std::ios_base::ate);
    fmeshArgument << ch << metricNumber;
    std::string                fixedMeshName = this->GetConfiguration()->GetCommandLineArgument(fmeshArgument.str());
    typename MeshType::Pointer fixedMesh; // default-constructed (null)
#ifdef ELX_NO_FILESYSTEM_ACCESS
    const std::string message = "File IO not supported in WebAssembly builds.";
    this->GetLogger().error(message);
    itkExceptionMacro(<< message);
#else
    if (itksys::SystemTools::GetFilenameLastExtension(fixedMeshName) == ".txt")
    {
      this->ReadTransformixPoints(fixedMeshName, fixedMesh);
    }
    else
    {
      this->ReadMesh(fixedMeshName, fixedMesh);
    }
#endif

    meshPointerContainer->SetElement(meshNumber, fixedMesh.GetPointer());
  }

  this->SetFixedMeshContainer(meshPointerContainer);

  auto dummyPointSet = PointSetType::New();
  this->SetFixedPointSet(dummyPointSet);  // TODO solve dirty hack
  this->SetMovingPointSet(dummyPointSet); // TODO solve dirty hack
  // itkCombinationImageToImageMetric.hxx checks if metric base class is ImageMetricType or PointSetMetricType.
  // This class is derived from SingleValuedPointSetToPointSetMetric which needs a moving pointset.
  // Without interfering with some general elastix files, this hack gives me the functionality that I needed.
  // TODO: make itkCombinationImageToImageMetric check for a base class metric that doesn't use an image or moving
  // pointset.

} // end BeforeRegistration()


/**
 * ***************** AfterEachIteration ***********************
 */

template <typename TElastix>
void
MissingStructurePenalty<TElastix>::AfterEachIteration()
{
  /** What is the current resolution level? */
  const unsigned int level = this->m_Registration->GetAsITKBaseType()->GetCurrentLevel();

  /** What is the current iteration number? */
  const unsigned int iter = this->m_Elastix->GetIterationCounter();

  /** Decide whether or not to write the result image this iteration. */
  bool writeResultMeshThisIteration = false;
  this->m_Configuration->ReadParameter(
    writeResultMeshThisIteration, "WriteResultMeshAfterEachIteration", "", level, 0, false);

  const std::string outputDirectoryPath = this->m_Configuration->GetCommandLineArgument("-out");

  /** Writing result mesh. */
  if (writeResultMeshThisIteration && !outputDirectoryPath.empty())
  {
    std::string componentLabel(this->GetComponentLabel());
    std::string metricNumber = componentLabel.substr(6, 2); // strip "Metric" keep number

    /** Create a name for the final result. */
    std::string resultMeshFormat = "vtk";
    this->m_Configuration->ReadParameter(resultMeshFormat, "ResultMeshFormat", 0, false);
    char ch = 'A';
    for (MeshIdType meshId = 0; meshId < this->m_NumberOfMeshes; ++meshId, ++ch)
    {

      std::ostringstream makeFileName;
      makeFileName << outputDirectoryPath << "resultmesh" << ch << metricNumber << "."
                   << this->m_Configuration->GetElastixLevel() << ".R" << level << ".It" << std::setfill('0')
                   << std::setw(7) << iter << "." << resultMeshFormat;

      try
      {
        this->WriteResultMesh(makeFileName.str(), meshId);
      }
      catch (const itk::ExceptionObject & excp)
      {
        this->GetLogger().error(std::ostringstream{} << "Exception caught: \n" << excp << "Resuming elastix.");
      }
    } // end for
  } // end if

} // end AfterEachIteration()


/**
 * ***************** AfterEachResolution ***********************
 */

template <typename TElastix>
void
MissingStructurePenalty<TElastix>::AfterEachResolution()
{
  /** What is the current resolution level? */
  const unsigned int level = this->m_Registration->GetAsITKBaseType()->GetCurrentLevel();

  /** Decide whether or not to write the result mesh this resolution. */
  bool writeResultMeshThisResolution = false;
  this->m_Configuration->ReadParameter(
    writeResultMeshThisResolution, "WriteResultMeshAfterEachResolution", "", level, 0, false);

  const std::string outputDirectoryPath = this->m_Configuration->GetCommandLineArgument("-out");

  /** Writing result mesh. */
  if (writeResultMeshThisResolution && !outputDirectoryPath.empty())
  {
    std::string componentLabel(this->GetComponentLabel());
    std::string metricNumber = componentLabel.substr(6, 2); // strip "Metric" keep number

    /** Create a name for the final result. */
    std::string resultMeshFormat = "vtk";
    this->m_Configuration->ReadParameter(resultMeshFormat, "ResultMeshFormat", 0, false);
    char ch = 'A';
    for (MeshIdType meshId = 0; meshId < this->m_NumberOfMeshes; ++meshId, ++ch)
    {

      std::ostringstream makeFileName;
      makeFileName << outputDirectoryPath << "resultmesh" << ch << metricNumber << "."
                   << this->m_Configuration->GetElastixLevel() << ".R" << level << "." << resultMeshFormat;

      try
      {
        this->WriteResultMesh(makeFileName.str(), meshId);
      }
      catch (const itk::ExceptionObject & excp)
      {
        this->GetLogger().error(std::ostringstream{} << "Exception caught: \n" << excp << "Resuming elastix.");
      }
    } // end for
  } // end if

} // end AfterEachResolution()


/**
 * ************** ReadMesh *********************
 */

template <typename TElastix>
unsigned int
MissingStructurePenalty<TElastix>::ReadMesh(const std::string & meshFileName, typename FixedMeshType::Pointer & mesh)
{
#ifdef ELX_NO_FILESYSTEM_ACCESS
  const std::string message = "File IO not supported in WebAssembly builds.";
  this->GetLogger().error(message);
  itkExceptionMacro(<< message);
  return 0;
#else
  /** Read the input mesh. */
  auto meshReader = itk::MeshFileReader<MeshType>::New();
  meshReader->SetFileName(meshFileName);
  this->GetLogger().info(std::ostringstream{} << "  Reading input mesh file: " << meshFileName);
  try
  {
    meshReader->UpdateLargestPossibleRegion();
  }
  catch (const itk::ExceptionObject & err)
  {
    this->GetLogger().error(std::ostringstream{} << "  Error while opening input mesh file.\n" << err);
  }

  /** Some user-feedback. */
  mesh = meshReader->GetOutput();
  unsigned long nrofpoints = mesh->GetNumberOfPoints();
  this->GetLogger().info(std::ostringstream{} << "  Number of specified input points: " << nrofpoints);

  return nrofpoints;
#endif
} // end ReadMesh()


/**
 * ******************* WriteResultMesh ********************
 */

template <typename TElastix>
void
MissingStructurePenalty<TElastix>::WriteResultMesh(const std::string & filename, MeshIdType meshId)
{
#ifdef ELX_NO_FILESYSTEM_ACCESS
  const std::string message = "File IO not supported in WebAssembly builds.";
  this->GetLogger().error(message);
  itkExceptionMacro(<< message);
#else
  /** Setup the pipeline. */

  /** Set the points of the latest transformation. */
  const MappedMeshContainerPointer mappedMeshContainer = this->GetModifiableMappedMeshContainer();
  FixedMeshPointer                 mappedMesh = mappedMeshContainer->ElementAt(meshId);

  /** Use pointer to the mesh data of fixedMesh; const_cast are assumed since outputMesh will only be used for writing
   * the output*/
  FixedMeshConstPointer fixedMesh = this->GetFixedMeshContainer()->ElementAt(meshId);
  bool                  tempSetPointData = (mappedMesh->GetPointData() == nullptr);
  bool                  tempSetCells = (mappedMesh->GetCells() == nullptr);
  bool                  tempSetCellData = (mappedMesh->GetCellData() == nullptr);

  if (tempSetPointData)
  {
    // temporarily set pointdata
    mappedMesh->SetPointData(const_cast<typename MeshType::PointDataContainer *>(fixedMesh->GetPointData()));
  }

  if (tempSetCells)
  {
    // temporarily set cells
    mappedMesh->SetCells(const_cast<typename MeshType::CellsContainer *>(fixedMesh->GetCells()));
  }
  if (tempSetCellData)
  {
    // temporarily set celldata
    mappedMesh->SetCellData(const_cast<typename MeshType::CellDataContainer *>(fixedMesh->GetCellData()));
  }

  mappedMesh->Modified();
  mappedMesh->Update();

  try
  {
    itk::WriteMesh(mappedMesh, filename);
  }
  catch (itk::ExceptionObject & excp)
  {
    /** Add information to the exception. */
    excp.SetLocation("MissingStructurePenalty - WriteResultMesh()");
    std::string err_str = excp.GetDescription();
    err_str += "\nError occurred while writing mapped mesh.\n";
    excp.SetDescription(err_str);

    /** Pass the exception to an higher level. */
    throw;
  }

  if (tempSetPointData)
  {
    // restore pointdata as undefined
    mappedMesh->SetPointData(nullptr);
  }

  if (tempSetCells)
  {
    // restore cells as undefined
    mappedMesh->SetCells(nullptr);
  }
  if (tempSetCellData)
  {
    // restore celldata as undefined
    mappedMesh->SetCellData(nullptr);
  }
#endif
} // end WriteResultMesh()


/**
 * ******************* ReadTransformixPoints ********************
 */

template <typename TElastix>
unsigned int
MissingStructurePenalty<TElastix>::ReadTransformixPoints(const std::string &          filename,
                                                         typename MeshType::Pointer & mesh) // const
{
#ifdef ELX_NO_FILESYSTEM_ACCESS
  const std::string message = "File IO not supported in WebAssembly builds.";
  this->GetLogger().error(message);
  itkExceptionMacro(<< message);
  return 0;
#else
  /*
  FB: Majority of the code is copied from elxTransformBase.hxx: TransformPointsSomePoints()
Function to read 2d structures by reading elastix point files (transformix format) and connecting
the sequence of points to form a 2d connected polydata contour.
  */
  /** Typedef's. */
  using FixedImageRegionType = typename FixedImageType::RegionType;
  using FixedImageOriginType = typename FixedImageType::PointType;
  using FixedImageSpacingType = typename FixedImageType::SpacingType;
  using FixedImageIndexType = typename FixedImageType::IndexType;
  using FixedImageIndexValueType = typename FixedImageIndexType::IndexValueType;
  using MovingImageIndexType = typename MovingImageType::IndexType;
  using FixedImageDirectionType = typename FixedImageType::DirectionType;

  using DummyIPPPixelType = unsigned char;
  using DummyMeshTraitsType =
    itk::DefaultStaticMeshTraits<DummyIPPPixelType, FixedImageDimension, FixedImageDimension, CoordinateType>;
  using DummyPointSetType = itk::PointSet<DummyIPPPixelType, FixedImageDimension, DummyMeshTraitsType>;
  using DeformationVectorType = itk::Vector<float, FixedImageDimension>;

  /** Construct an ipp-file reader. */
  auto ippReader = itk::TransformixInputPointFileReader<DummyPointSetType>::New();
  ippReader->SetFileName(filename);

  /** Read the input points. */
  this->GetLogger().info(std::ostringstream{} << "  Reading input point file: " << filename);
  try
  {
    ippReader->Update();
  }
  catch (const itk::ExceptionObject & err)
  {
    this->GetLogger().error(std::ostringstream{} << "  Error while opening input point file.\n" << err);
  }

  /** Some user-feedback. */
  if (ippReader->GetPointsAreIndices())
  {
    this->GetLogger().info("  Input points are specified as image indices.");
  }
  else
  {
    this->GetLogger().info("  Input points are specified in world coordinates.");
  }
  const unsigned int nrofpoints = ippReader->GetNumberOfPoints();
  this->GetLogger().info(std::ostringstream{} << "  Number of specified input points: " << nrofpoints);

  /** Get the set of input points. */
  typename DummyPointSetType::Pointer inputPointSet = ippReader->GetOutput();

  /** Create the storage classes. */
  std::vector<FixedImageIndexType> inputindexvec(nrofpoints);
  // MeshType::PointsContainerPointer inputpointvec = MeshType::PointsContainer
  // inputpointvec->Reserve(nrofpoints);
  std::vector<InputPointType> inputpointvec(nrofpoints);
  // std::vector< OutputPointType >        outputpointvec( nrofpoints );
  std::vector<FixedImageIndexType>   outputindexfixedvec(nrofpoints);
  std::vector<MovingImageIndexType>  outputindexmovingvec(nrofpoints);
  std::vector<DeformationVectorType> deformationvec(nrofpoints);

  const auto & resampleImageFilter = *(this->m_Elastix->GetElxResamplerBase()->GetAsITKBaseType());

  /** Make a temporary image with the right region info,
   * which we can use to convert between points and indices.
   * By taking the image from the resampler output, the UseDirectionCosines
   * parameter is automatically taken into account. */
  auto dummyImage = FixedImageType::New();
  dummyImage->SetRegions(
    FixedImageRegionType(resampleImageFilter.GetOutputStartIndex(), resampleImageFilter.GetSize()));
  dummyImage->SetOrigin(resampleImageFilter.GetOutputOrigin());
  dummyImage->SetSpacing(resampleImageFilter.GetOutputSpacing());
  dummyImage->SetDirection(resampleImageFilter.GetOutputDirection());

  /** Also output moving image indices if a moving image was supplied. */
  bool                              alsoMovingIndices = false;
  typename MovingImageType::Pointer movingImage = this->GetElastix()->GetMovingImage();
  if (movingImage.IsNotNull())
  {
    alsoMovingIndices = true;
  }

  /** Read the input points, as index or as point. */
  if (ippReader->GetPointsAreIndices())
  {
    for (unsigned int j = 0; j < nrofpoints; ++j)
    {
      /** The read point from the inutPointSet is actually an index
       * Cast to the proper type.
       */
      InputPointType point{};
      inputPointSet->GetPoint(j, &point);
      for (unsigned int i = 0; i < FixedImageDimension; ++i)
      {
        inputindexvec[j][i] = static_cast<FixedImageIndexValueType>(vnl_math::rnd(point[i]));
      }
      /** Compute the input point in physical coordinates. */
      dummyImage->TransformIndexToPhysicalPoint(inputindexvec[j], inputpointvec[j]);
    }
  }
  else
  {
    for (unsigned int j = 0; j < nrofpoints; ++j)
    {
      /** Compute index of nearest voxel in fixed image. */
      InputPointType point{};
      inputPointSet->GetPoint(j, &point);
      inputpointvec[j] = point;
      const auto fixedcindex = dummyImage->template TransformPhysicalPointToContinuousIndex<double>(point);
      for (unsigned int i = 0; i < FixedImageDimension; ++i)
      {
        inputindexvec[j][i] = static_cast<FixedImageIndexValueType>(vnl_math::rnd(fixedcindex[i]));
      }
    }
  }
  /** FB: create a mesh containing the points**/
  mesh = MeshType::New();
  mesh->SetPoints(inputPointSet->GetPoints());
  // MeshType::PointsContainer * meshpointset = dynamic_cast<MeshType::PointsContainer *>(inputpointvec);

  /** FB: make connected mesh (polygon) for data that is 2d by assuming the sequence of points being connected**/
  if constexpr (FixedImageDimension == 2)
  {
    using CellAutoPointer = typename MeshType::CellType::CellAutoPointer;
    using LineType = itk::LineCell<typename MeshType::CellType>;

    for (unsigned int i = 0; i < nrofpoints; ++i)
    {

      // Create a link to the previous point in the column (below the current point)
      CellAutoPointer line;
      line.TakeOwnership(new LineType);

      line->SetPointId(0, i); // line between points 0 and 1
      line->SetPointId(1, (i + 1) % nrofpoints);
      // std::cout << "Linked point: " << MeshIndex << " and " << MeshIndex - 1 << std::endl;
      mesh->SetCell(i, line);
    }
  }
  return nrofpoints;
#endif
} // end ReadTransformixPoints()


} // end namespace elastix

#endif // end #ifndef elxMissingStructurePenalty_hxx
