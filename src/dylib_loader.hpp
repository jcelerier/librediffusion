#pragma once

/**
 * Cross-platform dynamic library loader
 * Supports both POSIX (dlopen) and Windows (LoadLibrary)
 */

#if defined(_WIN32) || defined(_WIN64)
#define LIBREDIFFUSION_LOADER_WINDOWS 1
#if !defined(WIN32_LEAN_AND_MEAN)
#define WIN32_LEAN_AND_MEAN
#endif
#if !defined(NOMINMAX)
#define NOMINMAX
#endif
#include <windows.h>
#elif __has_include(<dlfcn.h>)
#define LIBREDIFFUSION_LOADER_POSIX 1
#include <dlfcn.h>
#else
  #error "No dynamic library loading support available"
#endif

#include <cassert>
#include <cstdio>
#include <algorithm>
#include <string>

namespace sd
{

#if defined(LIBREDIFFUSION_LOADER_WINDOWS)
namespace detail
{
// Paths travel as UTF-8 and are only turned into UTF-16 at the Win32 boundary, so a
// plugin installed under a non-ASCII user folder still resolves.
inline std::wstring widen(const std::string& s)
{
  if (s.empty())
    return {};
  const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
  std::wstring w(n, L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
  return w;
}

inline std::string narrow(const std::wstring& w)
{
  if (w.empty())
    return {};
  const int n = WideCharToMultiByte(
      CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
  std::string s(n, '\0');
  WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), s.data(), n, nullptr, nullptr);
  return s;
}

inline std::wstring get_path_variable()
{
  std::wstring cur;
  const DWORD n = GetEnvironmentVariableW(L"PATH", nullptr, 0);
  if (n > 0)
  {
    cur.resize(n);
    cur.resize(GetEnvironmentVariableW(L"PATH", cur.data(), n));
  }
  return cur;
}

inline bool is_executable_folder(const std::wstring& folder)
{
  std::wstring exe(32768, L'\0');
  exe.resize(GetModuleFileNameW(nullptr, exe.data(), (DWORD)exe.size()));
  const auto slash = exe.find_last_of(L"\\/");
  if (slash == std::wstring::npos)
    return false;
  exe.resize(slash);
  return CompareStringOrdinal(exe.data(), (int)exe.size(), folder.data(), (int)folder.size(), TRUE)
         == CSTR_EQUAL;
}

inline bool path_variable_contains(const std::wstring& path, std::wstring dir)
{
  CharLowerBuffW(dir.data(), (DWORD)dir.size());
  std::wstring lower = path;
  CharLowerBuffW(lower.data(), (DWORD)lower.size());
  std::size_t start = 0;
  while (start <= lower.size())
  {
    const auto end = std::min(lower.find(L';', start), lower.size());
    if (lower.compare(start, end - start, dir) == 0)
      return true;
    start = end + 1;
  }
  return false;
}
}
#endif

// Directory of the shared library containing this code, which for a Max /
// TouchDesigner plugin is the plugin's folder rather than the host executable's.
// UTF-8. Empty if the code is not in a shared library (fully static link).
inline std::string module_folder()
{
  std::string path;
#if defined(LIBREDIFFUSION_LOADER_WINDOWS)
  HMODULE hm = nullptr;
  if (GetModuleHandleExW(
          GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
              | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
          reinterpret_cast<LPCWSTR>(&module_folder), &hm)
      != 0)
  {
    std::wstring buf(32768, L'\0');
    const DWORD n = GetModuleFileNameW(hm, buf.data(), (DWORD)buf.size());
    buf.resize(n);
    path = detail::narrow(buf);
  }
  const char sep = '\\';
#elif defined(LIBREDIFFUSION_LOADER_POSIX)
  Dl_info info{};
  if (dladdr(reinterpret_cast<const void*>(&module_folder), &info) && info.dli_fname)
    path = info.dli_fname;
  const char sep = '/';
#endif
  const auto slash = path.find_last_of(sep);
  return slash == std::string::npos ? std::string{} : path.substr(0, slash);
}

/**
 * @brief Cross-platform dynamic library loader
 * 
 * Wraps dlopen/LoadLibrary for portable dynamic symbol loading.
 */
class dylib_loader
{
public:
  /**
   * @brief Load a dynamic library
   * @param name Library name (e.g., "librediffusion.dll" or "liblibrediffusion.so")
   */
  explicit dylib_loader(const char* const name) { m_handle = raw_load(name); }

  /**
   * @brief Try loading from multiple possible library names
   * @param names Null-terminated array of library names to try
   */
  explicit dylib_loader(const char* const* names)
  {
    // The runtime shipped inside a plugin package first: a plugin folder is never on
    // the OS search path, so it is only reachable relative to the module, and a
    // librediffusion found elsewhere on the system may be a release whose C API does not
    // match the one this code was built against. Layouts:
    //   ""                        TouchDesigner Plugins/<pkg>/, next to the plugin
    //   support/librediffusion    the release bundle
    //   ../support                a Max package: externals/<x>.mxe64 -> support/
    const auto dir = module_folder();
    if (!dir.empty())
    {
#if defined(LIBREDIFFUSION_LOADER_WINDOWS)
      const char* const sep = "\\";
      const char* const subs[]
          = {"", "support\\librediffusion", "..\\support", "..\\support\\librediffusion"};
#else
      const char* const sep = "/";
      const char* const subs[]
          = {"", "support/librediffusion", "../support", "../support/librediffusion"};
#endif
      for (const char* const sub : subs)
      {
        std::string base = dir + sep;
        if (*sub)
          base += std::string{sub} + sep;
        for (const char* const* p = names; *p != nullptr; ++p)
          if ((m_handle = raw_load((base + *p).c_str())))
            return;
      }
    }

    // Then the plain name: a system install, LD_LIBRARY_PATH, the AppImage AppRun,
    // which prepends every <root>/support/* holding shared libs, or the folder of
    // ossia-score.exe on Windows.
    for (const char* const* p = names; *p != nullptr; ++p)
      if ((m_handle = raw_load(*p)))
        return;
  }

  dylib_loader(const dylib_loader&) = delete;
  dylib_loader& operator=(const dylib_loader&) = delete;

  dylib_loader(dylib_loader&& other) noexcept
      : m_handle{other.m_handle}
  {
    other.m_handle = nullptr;
  }

  dylib_loader& operator=(dylib_loader&& other) noexcept
  {
    if (this != &other)
    {
      close();
      m_handle = other.m_handle;
      other.m_handle = nullptr;
    }
    return *this;
  }

  ~dylib_loader() { close(); }

private:
  static void* raw_load(const char* const path)
  {
#if defined(LIBREDIFFUSION_LOADER_WINDOWS)
    std::wstring w = detail::widen(path);
    const auto slash = w.find_last_of(L"\\/");
    if (slash == std::wstring::npos)
      return LoadLibraryW(w.c_str());

    // A full path, i.e. a runtime shipped next to a plugin in a host (TouchDesigner,
    // Max) whose own folder is the one Windows searches:
    //  * LoadLibraryA(path) alone fails with ERROR_MOD_NOT_FOUND, as the DLLs that
    //    librediffusion.dll imports (cudart, cuBLAS, cuDNN, TensorRT, the MSVC
    //    runtime) are not looked for next to it. LOAD_WITH_ALTERED_SEARCH_PATH makes
    //    the loader search its folder for them.
    //  * That does not cover the libraries loaded later by name, on demand: cuDNN's
    //    dispatcher (cudnn64_9.dll) loads cudnn_graph64_9.dll and the engine libraries
    //    on first use, TensorRT its builder resources. Those only use the process search
    //    path, so the folder is put in front of PATH for this process.
    for (auto& c : w)
      if (c == L'/')
        c = L'\\';
    if (GetFileAttributesW(w.c_str()) == INVALID_FILE_ATTRIBUTES)
      return nullptr;

    const std::wstring folder = w.substr(0, slash);
    const std::wstring previous_path = detail::get_path_variable();
    // Not when the runtime sits next to the executable (ossia score): that folder is
    // already the first one Windows searches, and leaving PATH alone keeps the child
    // processes (the engine builder's Python) from inheriting it.
    const bool add_to_path = !detail::is_executable_folder(folder)
                             && !detail::path_variable_contains(previous_path, folder);
    if (add_to_path)
      SetEnvironmentVariableW(
          L"PATH",
          (previous_path.empty() ? folder : folder + L";" + previous_path).c_str());

    void* const handle = LoadLibraryExW(w.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!handle && add_to_path)
    {
      const DWORD err = GetLastError();
      SetEnvironmentVariableW(L"PATH", previous_path.c_str());
      SetLastError(err);
    }
    return handle;
#elif defined(LIBREDIFFUSION_LOADER_POSIX)
    return dlopen(path, RTLD_LAZY | RTLD_LOCAL);
#endif
  }

public:

  /**
   * @brief Load a symbol from the library
   * @tparam T Function pointer type
   * @param sym Symbol name
   * @return Function pointer, or nullptr if not found
   */
  template <typename T>
  T symbol(const char* const sym) const noexcept
  {
    if (!m_handle)
      return nullptr;

#if defined(LIBREDIFFUSION_LOADER_WINDOWS)
    return reinterpret_cast<T>(GetProcAddress(static_cast<HMODULE>(m_handle), sym));
#elif defined(LIBREDIFFUSION_LOADER_POSIX)
    return reinterpret_cast<T>(dlsym(m_handle, sym));
#endif
  }

  /**
   * @brief Check if the library was loaded successfully
   */
  explicit operator bool() const noexcept { return m_handle != nullptr; }

  /**
   * @brief Get the last error message (platform-specific)
   */
  static const char* last_error() noexcept
  {
#if defined(LIBREDIFFUSION_LOADER_WINDOWS)
    thread_local static char buffer[256];
    FormatMessageA(
        FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        nullptr, GetLastError(), MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
        buffer, sizeof(buffer), nullptr);
    return buffer;
#elif defined(LIBREDIFFUSION_LOADER_POSIX)
    return dlerror();
#endif
  }

private:
  void close() noexcept
  {
    if (m_handle)
    {
#if defined(LIBREDIFFUSION_LOADER_WINDOWS)
      FreeLibrary(static_cast<HMODULE>(m_handle));
#elif defined(LIBREDIFFUSION_LOADER_POSIX)
      dlclose(m_handle);
#endif
      m_handle = nullptr;
    }
  }

  void* m_handle{nullptr};
};

} // namespace sd

/*===========================================================================*/
/* Symbol Loading Macros                                                     */
/*===========================================================================*/

/**
 * Helper macros for declaring and initializing function pointer members.
 * 
 * Usage:
 *   // In struct definition:
 *   LIBREDIFFUSION_SYMBOL_DEF(sd, config_create);  // declares: decltype(&::sd_config_create) config_create{};
 *   
 *   // In constructor:
 *   LIBREDIFFUSION_SYMBOL_INIT(sd, config_create); // loads symbol "sd_config_create" into config_create
 */

// String concatenation helpers
#define LIBREDIFFUSION_SYMBOL_STR_IMPL(x) #x
#define LIBREDIFFUSION_SYMBOL_STR(x) LIBREDIFFUSION_SYMBOL_STR_IMPL(x)
#define LIBREDIFFUSION_SYMBOL_CAT_IMPL(a, b) a##_##b
#define LIBREDIFFUSION_SYMBOL_CAT(a, b) LIBREDIFFUSION_SYMBOL_CAT_IMPL(a, b)

// Main symbol macros
#define LIBREDIFFUSION_SYMBOL_NAME_STR(prefix, name) \
  LIBREDIFFUSION_SYMBOL_STR(LIBREDIFFUSION_SYMBOL_CAT(prefix, name))
#define LIBREDIFFUSION_SYMBOL_FULL_NAME(prefix, name) \
  LIBREDIFFUSION_SYMBOL_CAT(prefix, name)

/**
 * @brief Declare a function pointer member
 * @param prefix Symbol prefix (e.g., sd)
 * @param name Symbol name without prefix (e.g., config_create)
 * 
 * Expands to: decltype(&::sd_config_create) config_create{};
 */
#define LIBREDIFFUSION_SYMBOL_DEF(prefix, name) \
  decltype(&::LIBREDIFFUSION_SYMBOL_FULL_NAME(prefix, name)) name { }

/**
 * @brief Initialize a function pointer from the library
 * @param prefix Symbol prefix (e.g., sd)
 * @param name Symbol name without prefix (e.g., config_create)
 * 
 * Sets available = false and returns if symbol not found.
 */
#define LIBREDIFFUSION_SYMBOL_INIT(prefix, name)                                        \
  do                                                                                    \
  {                                                                                     \
    name                                                                                \
        = m_library.symbol<decltype(&::LIBREDIFFUSION_SYMBOL_FULL_NAME(prefix, name))>( \
            LIBREDIFFUSION_SYMBOL_NAME_STR(prefix, name));                              \
    if(!name)                                                                           \
    {                                                                                   \
      fprintf(                                                                          \
          stderr,                                                                       \
          "missing: '" #name "' ; " LIBREDIFFUSION_SYMBOL_NAME_STR(prefix, name) "\n"); \
      available = false;                                                                \
      return;                                                                           \
    }                                                                                   \
  } while(0)

/**
 * @brief Declare with custom member name (for C++ keywords)
 * @param prefix Symbol prefix
 * @param name Actual symbol name suffix  
 * @param member Member variable name
 */
#define LIBREDIFFUSION_SYMBOL_DEF2(prefix, name, member) \
  decltype(&::LIBREDIFFUSION_SYMBOL_FULL_NAME(prefix, name)) member { }

/**
 * @brief Initialize with custom member name
 */
#define LIBREDIFFUSION_SYMBOL_INIT2(prefix, name, member)                               \
  do                                                                                    \
  {                                                                                     \
    member                                                                              \
        = m_library.symbol<decltype(&::LIBREDIFFUSION_SYMBOL_FULL_NAME(prefix, name))>( \
            LIBREDIFFUSION_SYMBOL_NAME_STR(prefix, name));                              \
    if(!member)                                                                         \
    {                                                                                   \
      available = false;                                                                \
      return;                                                                           \
    }                                                                                   \
  } while(0)
