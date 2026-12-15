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

/** If running on a Windows-system, include "windows.h".
 *  This is to set the priority, but which does not work on cygwin.
 */

#if defined(_WIN32) && !defined(__CYGWIN__)
#  include <windows.h>
#else
#  include <dlfcn.h>
#endif

#include "elxMainBase.h"
#include "elxComponentLoader.h"
#include "elxConversion.h"

#include "elxMacro.h"
#include "itkMultiThreaderBase.h"

#ifdef ELASTIX_USE_OPENCL
#  include "../ITKimprovements/itkOpenCLContext.h"
#  include "itkOpenCLSetup.h"
#endif

#include <cstdlib>
#include <limits>
#include <sstream>

namespace elastix
{

/**
 * ********************* Constructor ****************************
 */

MainBase::MainBase() = default;

/**
 * ********************* SetLogger ****************************
 */
void
MainBase::SetLogger(const log & logger)
{
  m_Logger = logger;
  m_Configuration->SetLogger(logger);
} // end SetLogger

/**
 * ********************* GetMutableComponentDatabase ****************************
 */
ComponentDatabase &
MainBase::GetMutableComponentDatabase(const log & logger)
{
  // Improved thread-safety by using C++11 "magic statics". Note that the components are loaded only once, so the
  // loading is reported only to the logger of the very first call.
  static const auto staticComponentDatabase = [&logger] {
    const auto componentDatabase = ComponentDatabase::New();
    const auto componentLoader = ComponentLoader::New();
    componentLoader->SetComponentDatabase(componentDatabase);

    if (componentLoader->LoadComponents(logger) != 0)
    {
      logger.error("Loading components failed");
    }
    return componentDatabase; // SmartPointer
  }();

  return *staticComponentDatabase;
} // end GetMutableComponentDatabase

/**
 * ********************* GetComponentDatabase ****************************
 */
const ComponentDatabase &
MainBase::GetComponentDatabase(const log & logger)
{
  return GetMutableComponentDatabase(logger);
} // end GetComponentDatabase()


/**
 * ********************** Destructor ****************************
 */

MainBase::~MainBase()
{
#ifdef ELASTIX_USE_OPENCL
  itk::OpenCLContext::Pointer context = itk::OpenCLContext::GetInstance();
  if (context->IsCreated())
  {
    context->Release();
  }
#endif
} // end Destructor


/**
 * **************************** Run *****************************
 */

int
MainBase::Run(const ArgumentMapType & argmap)
{
  /** Initialize the configuration object with the
   * command line parameters entered by the user.
   */
  if (m_Configuration->Initialize(argmap) != 0)
  {
    this->GetLogger().error("ERROR: Something went wrong during initialization of the configuration object.");
  }
  return this->Run();
} // end Run()


/**
 * ************************* GetElastixBase ***************************
 */

ElastixBase &
MainBase::GetElastixBase() const
{
  /** Convert ElastixAsObject to a pointer to an ElastixBase. */
  const auto elastixBase = dynamic_cast<ElastixBase *>(m_Elastix.GetPointer());
  if (elastixBase == nullptr)
  {
    itkExceptionMacro("Probably GetElastixBase() is called before having called Run()");
  }

  return *elastixBase;

} // end GetElastixBase()

/**
 * ************************* TryLoadComponentPlugin ***************************
 */

bool
MainBase::TryLoadComponentPlugin(const ComponentDescriptionType & componentName, const log & logger)
{
  // Only lazy-load for IMPACT (keep it minimal).
  if (componentName != "Impact")
  {
    return false;
  }

  // Try CUDA first, then CPU.
  const std::vector<std::string> pluginCandidates = { "ImpactMetricCuda", "ImpactMetric" };

  // Keep the most recent loader error, to report something useful at the end.
  std::string lastError;

  for (const auto & pluginName : pluginCandidates)
  {
    // Note: this is the symbol name exported by the plugin (extern "C").
    const std::string installSymbol = "ImpactMetricInstallComponent";
    const std::string setThreadsSymbol = "ImpactMetricSetThreads";

#if defined(_WIN32) && !defined(__CYGWIN__)
    const std::string libFileName = pluginName + ".dll";

    HMODULE handle = LoadLibraryA(libFileName.c_str());
    if (!handle)
    {
      lastError = "LoadLibrary failed for " + libFileName;
      continue;
    }

    using InstallFunc = int (*)(elastix::ComponentDatabase *);
    auto fn = reinterpret_cast<InstallFunc>(GetProcAddress(handle, installSymbol.c_str()));
    if (!fn)
    {
      lastError = "GetProcAddress failed for symbol " + installSymbol + " in " + libFileName;
      continue;
    }
#else
    // Linux and MacOS have the same convention for plugin file names.
    const std::string libFileName = "lib" + pluginName + ".so";

    dlerror(); // clear any old error state

    void * handle = dlopen(libFileName.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle)
    {
      const char * e = dlerror();
      lastError = std::string("dlopen failed for ") + libFileName + ": " + (e ? e : "");
      continue;
    }

    dlerror(); // clear before dlsym
    using InstallFunc = int (*)(elastix::ComponentDatabase *);
    auto fn = reinterpret_cast<InstallFunc>(dlsym(handle, installSymbol.c_str()));

    if (const char * e = dlerror())
    {
      lastError = std::string("dlsym failed for symbol ") + installSymbol + " in " + libFileName + ": " + e;
      continue;
    }

    if (!fn)
    {
      lastError = "dlsym returned null for symbol " + installSymbol + " in " + libFileName;
      continue;
    }
#endif

    // A plugin that links its own copy of ITK gets the thread limits -threads set in elastix's copy.
    using SetThreadsFunc = void (*)(unsigned int, unsigned int);
#if defined(_WIN32) && !defined(__CYGWIN__)
    const auto setThreads = reinterpret_cast<SetThreadsFunc>(GetProcAddress(handle, setThreadsSymbol.c_str()));
#else
    const auto setThreads = reinterpret_cast<SetThreadsFunc>(dlsym(handle, setThreadsSymbol.c_str()));
#endif
    if (setThreads)
    {
      setThreads(itk::MultiThreaderBase::GetGlobalMaximumNumberOfThreads(),
                 itk::MultiThreaderBase::GetGlobalDefaultNumberOfThreads());
    }

    const int ret = fn(&GetMutableComponentDatabase(logger));
    if (ret != 0)
    {
      lastError = "InstallComponent returned non-zero (" + std::to_string(ret) + ") for " + libFileName;
      continue;
    }

    logger.info(std::ostringstream{} << "Lazy-loaded IMPACT plugin '" << pluginName << "'.");
    return true;
  }

  logger.error(
    std::ostringstream{} << "IMPACT requested but could not be loaded.\n"
                         << "Tried plugins: ImpactMetricCuda, ImpactMetric\n"
                         << "Last error: " << (lastError.empty() ? "(none)" : lastError) << "\n"
                         << "Hint: ensure the plugin is on the loader search path and that the corresponding LibTorch "
                         << "dependencies are available (LD_LIBRARY_PATH / PATH).");

  return false;
} // TryLoadComponentPlugin()

MainBase::ObjectPointer
MainBase::CreateComponent(const ComponentDescriptionType & name)
{

  /** 1) Try to create the component from the already installed database. */
  if (const PtrToCreator creator = GetComponentDatabase(m_Logger).GetCreator(name, m_DBIndex, m_Logger))
  {
    if (const ObjectPointer component = creator())
    {
      return component;
    }
  }
  /** 2) Not found: try to lazy-load a plugin that may provide this component,
   *     and retry exactly once.
   */
  if (TryLoadComponentPlugin(name, m_Logger))
  {
    if (const PtrToCreator creator = GetComponentDatabase(m_Logger).GetCreator(name, m_DBIndex, m_Logger))
    {
      if (const ObjectPointer component = creator())
      {
        return component;
      }
    }
  }
  /** 3) Still not available: give a clear and fatal error. */
  itkExceptionMacro("The following component could not be created: " << name);
} // end CreateComponent()


/**
 * *********************** CreateComponents *****************************
 */

MainBase::ObjectContainerPointer
MainBase::CreateComponents(const std::string &              key,
                           const ComponentDescriptionType & defaultComponentName,
                           int &                            errorcode,
                           bool                             mandatoryComponent)
{
  ComponentDescriptionType componentName = defaultComponentName;
  unsigned int             componentnr = 0;
  ObjectContainerPointer   objectContainer = ObjectContainerType::New();
  objectContainer->Initialize();

  /** Read the component name.
   * If the user hasn't specified any component names, use
   * the default, and give a warning.
   */
  bool found = m_Configuration->ReadParameter(componentName, key, componentnr, true);

  /** If the default equals "" (so no default), the mandatoryComponent
   * flag is true, and not component was given by the user,
   * then elastix quits.
   */
  if (!found && (defaultComponentName.empty()))
  {
    if (mandatoryComponent)
    {
      this->GetLogger().error(std::ostringstream{} << "ERROR: the following component has not been specified: " << key);
      errorcode = 1;
      return objectContainer;
    }
    else
    {
      /* Just return an empty container without nagging. */
      errorcode = 0;
      return objectContainer;
    }
  }

  /** Try creating the specified component. */
  try
  {
    objectContainer->CreateElementAt(componentnr) = this->CreateComponent(componentName);
  }
  catch (const itk::ExceptionObject & excp)
  {
    this->GetLogger().error(std::ostringstream{} << "ERROR: error occurred while creating " << key << " " << componentnr
                                                 << ".\n"
                                                 << excp);
    errorcode = 1;
    return objectContainer;
  }

  /** Check if more than one component name is given. */
  while (found)
  {
    ++componentnr;
    found = m_Configuration->ReadParameter(componentName, key, componentnr, false);
    if (found)
    {
      try
      {
        objectContainer->CreateElementAt(componentnr) = this->CreateComponent(componentName);
      }
      catch (const itk::ExceptionObject & excp)
      {
        this->GetLogger().error(std::ostringstream{} << "ERROR: error occurred while creating " << key << " "
                                                     << componentnr << ".\n"
                                                     << excp);
        errorcode = 1;
        return objectContainer;
      }
    } // end if
  } // end while

  return objectContainer;

} // end CreateComponents()


/**
 * *********************** SetProcessPriority *************************
 */

void
MainBase::SetProcessPriority() const
{
  /** If wanted, set the priority of this process high or below normal. */
  std::string processPriority = m_Configuration->GetCommandLineArgument("-priority");
  if (processPriority == "high")
  {
#if defined(_WIN32) && !defined(__CYGWIN__)
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
#endif
  }
  else if (processPriority == "abovenormal")
  {
#if defined(_WIN32) && !defined(__CYGWIN__)
    SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS);
#endif
  }
  else if (processPriority == "normal")
  {
#if defined(_WIN32) && !defined(__CYGWIN__)
    SetPriorityClass(GetCurrentProcess(), NORMAL_PRIORITY_CLASS);
#endif
  }
  else if (processPriority == "belownormal")
  {
#if defined(_WIN32) && !defined(__CYGWIN__)
    SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
#endif
  }
  else if (processPriority == "idle")
  {
#if defined(_WIN32) && !defined(__CYGWIN__)
    SetPriorityClass(GetCurrentProcess(), IDLE_PRIORITY_CLASS);
#endif
  }
  else if (!processPriority.empty())
  {
    this->GetLogger().warn(
      "Unsupported -priority value. Specify one of <high, abovenormal, normal, belownormal, idle, ''>.");
  }

} // end SetProcessPriority()


/**
 * *********************** SetMaximumNumberOfThreads *************************
 */

void
MainBase::SetMaximumNumberOfThreads() const
{
  // Get the number of threads from the command line. If supplied, set the maximum number of threads.
  const auto commandLineKey = "-threads";

  if (const std::string commandLineArgument = m_Configuration->GetCommandLineArgument(commandLineKey);
      !commandLineArgument.empty())
  {
    if (itk::ThreadIdType numberOfThreads{}; Conversion::StringToValue(commandLineArgument, numberOfThreads))
    {
      itk::MultiThreaderBase::SetGlobalMaximumNumberOfThreads(numberOfThreads);

      // The following statement (getting and setting GlobalDefaultNumberOfThreads) may look redundant, but it's not
      // (using ITK 5.4.0)! The Set function ensures that GlobalDefaultNumberOfThreads <= GlobalMaximumNumberOfThreads.
      // (GlobalDefaultNumberOfThreads is important, as ITK uses this number when constructing the ThreadPool.)
      itk::MultiThreaderBase::SetGlobalDefaultNumberOfThreads(
        itk::MultiThreaderBase::GetGlobalDefaultNumberOfThreads());
    }
    else
    {
      itkExceptionMacro("\"" << commandLineKey << "\" command-line argument \"" << commandLineArgument
                             << "\" must be a positive " << std::numeric_limits<itk::ThreadIdType>::digits
                             << "-bits number.");
    }
  }
} // end SetMaximumNumberOfThreads()

} // end namespace elastix
