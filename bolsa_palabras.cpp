// ============================================================================
// Proyecto Clausura - Cómputo Paralelo y en la Nube (ITAM)
// Bolsa de palabras con MPI
// Autores: Irene Escudero y Marcio Tellez
//
// Qué hace: baja varios libros de Project Gutenberg, cuenta cuántas veces sale
// cada palabra en cada libro y guarda la matriz en un CSV (un renglón por libro,
// una columna por palabra). Lo hace de dos formas, serial y con MPI, y compara
// los tiempos para sacar el speed-up.
//
// Cómo se usa:
//   mpiexec -n <procesos> bolsa_palabras.exe <urls.txt> <salida.csv> [repeticiones] [--sin-descarga]
//
//   <procesos>      número de procesos MPI (se pone con -n)
//   <urls.txt>      una línea por libro: <url> [nombre]. Las líneas vacías y las
//                   que empiezan con # se ignoran.
//   <salida.csv>    aquí se guarda la matriz
//   [repeticiones]  cuántas veces se repite la medición (por defecto 7)
//   --sin-descarga  no vuelve a bajar los libros que ya están en la carpeta libros/
//
// Las palabras se sacan igual que en el notebook del curso (CountVectorizer de
// sklearn): todo en minúsculas, una palabra son 2 o más letras/números/guión bajo
// seguidos, y las columnas van en orden alfabético.
//
// Idea de la versión paralela (el detalle está en cada función):
//   1. Se parten los libros en pedazos y se reparten entre los procesos.
//      Cada proceso cuenta las palabras de sus pedazos.
//   2. Cada palabra se manda al proceso que le toca según su primera letra.
//   3. Cada proceso junta los conteos de sus palabras y las ordena.
//   4. El proceso 0 recibe todo ya ordenado y solo lo pega en orden.
// ============================================================================
#include <mpi.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace std;
namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// Estructuras
// ---------------------------------------------------------------------------
struct Libro {
    string url;     // de dónde se baja
    string nombre;  // cómo se llama el renglón en el CSV
    string ruta;    // dónde queda guardado (libros/<nombre>.txt)
    long tam = 0;   // tamaño en bytes
};

struct Tarea {      // un pedazo de un libro: los bytes de ini a fin
    int libro;
    long ini, fin;
};

struct Resultado {          // la matriz ya terminada
    vector<string> vocab;   // las palabras (columnas), en orden alfabético
    vector<int> W;          // W[j*k + b] = veces que la palabra j sale en el libro b
    int k = 0;              // número de libros
};

// ---------------------------------------------------------------------------
// Separar el texto en palabras
// ---------------------------------------------------------------------------

// Letras sin acento, números y guión bajo
static inline bool ascii_palabra(unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') ||
           (c >= 'A' && c <= 'Z') || c == '_';
}

// Recorre el texto p[0..n) y suma al mapa m las palabras que encuentre.
// El archivo está en UTF-8, así que las letras con acento (é, ñ, æ, œ...) ocupan
// 2 bytes y hay que leerlas completas para no partirlas.
static void contar(const char* p, size_t n, unordered_map<string, int>& m) {
    string tok;          // la palabra que se va armando
    tok.reserve(48);
    int len = 0;         // cuántas letras lleva
    size_t i = 0;
    while (true) {
        bool es_palabra = false;
        unsigned char out[2] = {0, 0};   // la letra ya en minúscula
        int nb = 0;                      // cuántos bytes tiene
        size_t avance = 1;               // cuántos bytes avanzar
        if (i < n) {
            unsigned char c = (unsigned char)p[i];
            if (c < 0x80) {
                // letra normal: se pasa a minúscula
                if (ascii_palabra(c)) {
                    es_palabra = true;
                    out[0] = (c >= 'A' && c <= 'Z') ? (unsigned char)(c + 32) : c;
                    nb = 1;
                }
            } else if (c >= 0xC2 && c <= 0xDF && i + 1 < n && ((unsigned char)p[i + 1] & 0xC0) == 0x80) {
                // letra de 2 bytes. Se saca su código (cp) para saber si es letra
                unsigned cp = ((c & 0x1F) << 6) | ((unsigned char)p[i + 1] & 0x3F);
                avance = 2;
                if (cp >= 0xC0 && cp <= 0x24F && cp != 0xD7 && cp != 0xF7) {
                    es_palabra = true;
                    // pasarla a minúscula (en cada rango la regla es distinta)
                    if (cp >= 0xC0 && cp <= 0xDE) cp += 32;
                    else if ((cp >= 0x100 && cp <= 0x137) || (cp >= 0x14A && cp <= 0x177)) { if (cp % 2 == 0) cp++; }
                    else if ((cp >= 0x139 && cp <= 0x148) || (cp >= 0x179 && cp <= 0x17E)) { if (cp % 2 == 1) cp++; }
                    else if (cp == 0x178) cp = 0xFF;
                    out[0] = (unsigned char)(0xC0 | (cp >> 6));
                    out[1] = (unsigned char)(0x80 | (cp & 0x3F));
                    nb = 2;
                }
            } else if (c >= 0xC0) {
                // otro símbolo de varios bytes (comillas curvas, rayas...): no es
                // palabra, solo hay que saltarlo completo
                avance = (c >= 0xF0) ? 4 : (c >= 0xE0) ? 3 : 2;
                if (i + avance > n) avance = n - i;
            }
        }
        if (es_palabra) {
            tok.append((const char*)out, nb);
            len++;
        } else {
            // se acabó la palabra: se cuenta solo si tiene 2 letras o más
            if (len >= 2) m[tok]++;
            tok.clear();
            len = 0;
        }
        if (i >= n) break;
        i += avance;
    }
}

// ---------------------------------------------------------------------------
// Leer archivos
// ---------------------------------------------------------------------------

// Tamaño de un archivo en bytes (-1 si no existe)
static long tam_archivo(const string& ruta) {
    FILE* f = fopen(ruta.c_str(), "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long t = ftell(f);
    fclose(f);
    return t;
}

// Un byte que separa palabras (espacio, salto de línea, signo de puntuación...)
static inline bool sep_ascii(unsigned char c) { return c < 0x80 && !ascii_palabra(c); }

// Cuenta las palabras del pedazo [ini, fin) de un archivo que mide 'tam' bytes.
//
// Los pedazos se cortan en cualquier byte, sin fijarse en el texto, y eso puede
// partir una palabra por la mitad. Para evitar que se pierda o se cuente doble
// usamos esta regla: cada pedazo cuenta las palabras que EMPIEZAN dentro de él.
//   - arranca en el primer separador que encuentre desde 'ini' (lo de antes es
//     el final de una palabra que ya cuenta el pedazo anterior)
//   - termina en el primer separador que encuentre desde 'fin' (así acaba la
//     última palabra que empezó en este pedazo)
// El final de un pedazo y el inicio del siguiente se buscan desde el mismo byte,
// por eso caen en el mismo lugar. Como el corte siempre es en un separador ASCII,
// tampoco se parte una letra con acento.
static void procesar_rango(const string& ruta, long ini, long fin, long tam,
                           unordered_map<string, int>& m) {
    if (fin <= ini) return;
    FILE* f = fopen(ruta.c_str(), "rb");
    if (!f) { fprintf(stderr, "No pude abrir %s\n", ruta.c_str()); MPI_Abort(MPI_COMM_WORLD, 1); }
    long extra = 4096;  // bytes de más que se leen después de 'fin' para terminar la última palabra
    vector<char> buf;
    while (true) {
        long lee_fin = min(tam, fin + extra);
        buf.resize((size_t)(lee_fin - ini));
        fseek(f, ini, SEEK_SET);
        size_t leidos = fread(buf.data(), 1, buf.size(), f);
        buf.resize(leidos);
        // dónde empieza de verdad el pedazo (el primero arranca en 0)
        size_t s = 0;
        if (ini > 0)
            while (s < buf.size() && !sep_ascii((unsigned char)buf[s])) s++;
        // dónde termina de verdad
        size_t e;
        if (fin >= tam) {
            e = buf.size();   // es el último pedazo: llega hasta el final del archivo
        } else {
            e = (size_t)(fin - ini);
            while (e < buf.size() && !sep_ascii((unsigned char)buf[e])) e++;
            // si no apareció ningún separador, se leen más bytes y se intenta otra vez
            if (e >= buf.size() && lee_fin < tam) { extra *= 4; continue; }
        }
        if (s < e) contar(buf.data() + s, e - s, m);
        break;
    }
    fclose(f);
}

// Parte cada libro en pedazos de aprox. total/(2q) bytes (nunca menos de 64 KB).
// No abre ningún archivo: solo usa los tamaños, y todos los procesos obtienen la
// misma lista sin tener que mandarse nada. Con más pedazos que procesos es más
// fácil dejar a todos con la misma carga, aunque haya pocos libros o de tamaños
// muy distintos.
static vector<Tarea> construir_tareas(const vector<Libro>& libros, int q) {
    long total = 0;
    for (auto& l : libros) total += l.tam;
    long pedazo = max(65536L, total / (2L * q));
    vector<Tarea> tareas;
    for (int b = 0; b < (int)libros.size(); b++)
        for (long ini = 0; ini < libros[b].tam; ini += pedazo)
            tareas.push_back({b, ini, min(libros[b].tam, ini + pedazo)});
    return tareas;
}

// Decide qué proceso hace cada pedazo. Se ordenan de mayor a menor y cada uno se
// le da al proceso que lleva menos bytes hasta ese momento. También sale igual en
// todos los procesos, no hay que comunicar nada.
static vector<int> asignar_tareas(const vector<Tarea>& tareas, int q) {
    vector<int> idx(tareas.size());
    iota(idx.begin(), idx.end(), 0);
    stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
        return tareas[a].fin - tareas[a].ini > tareas[b].fin - tareas[b].ini;
    });
    vector<long> carga(q, 0);
    vector<int> dueno(tareas.size());
    for (int t : idx) {
        int r = (int)(min_element(carga.begin(), carga.end()) - carga.begin());
        dueno[t] = r;
        carga[r] += tareas[t].fin - tareas[t].ini;
    }
    return dueno;
}

// Tiempos de cada fase (solo para ver dónde se va el tiempo; se imprimen si
// existe la variable de entorno BOLSA_PERFIL)
static double P[8] = {0}, S_cuenta = 0, S_une = 0;

// ---------------------------------------------------------------------------
// Juntar los conteos
// ---------------------------------------------------------------------------
// Recibe una lista de datos (palabra, libro, cuenta) y arma la lista de palabras
// ordenada y la matriz W. 'recorrer' es una función que da esos datos uno por uno
// llamando a cb(palabra, libro, cuenta). Se usa dos veces: la primera para
// numerar las palabras distintas y la segunda para sumar los conteos.
// Las palabras son string_view, o sea que solo apuntan al texto original, no se copian.
template <class Recorrer>
static void unir(int k, Recorrer recorrer, vector<string_view>& pal, vector<int>& W) {
    unordered_map<string_view, int> id;   // palabra -> número
    vector<string_view> orig;             // palabras en el orden en que aparecieron
    vector<int> gid;                      // número de palabra de cada dato
    recorrer([&](string_view w, int, int) {
        auto it = id.find(w);
        if (it == id.end()) {
            it = id.emplace(w, (int)orig.size()).first;
            orig.push_back(w);
        }
        gid.push_back(it->second);
    });
    // ordenar alfabéticamente: col[x] dice en qué columna quedó la palabra número x
    vector<int> orden(orig.size());
    iota(orden.begin(), orden.end(), 0);
    sort(orden.begin(), orden.end(), [&](int a, int b) { return orig[a] < orig[b]; });
    vector<int> col(orig.size());
    pal.resize(orig.size());
    for (size_t j = 0; j < orden.size(); j++) {
        col[orden[j]] = (int)j;
        pal[j] = orig[orden[j]];
    }
    // sumar los conteos en su lugar de la matriz
    W.assign(orig.size() * (size_t)k, 0);
    size_t t = 0;
    recorrer([&](string_view, int b, int c) { W[(size_t)col[gid[t]] * k + b] += c; t++; });
}

// ---------------------------------------------------------------------------
// Versión serial (la corre solo el proceso 0)
// ---------------------------------------------------------------------------
static Resultado bolsa_serial(const vector<Libro>& libros) {
    int k = (int)libros.size();
    double t0 = MPI_Wtime();
    // un mapa palabra -> cuenta por cada libro
    vector<unordered_map<string, int>> mapas(k);
    for (int b = 0; b < k; b++) procesar_rango(libros[b].ruta, 0, libros[b].tam, libros[b].tam, mapas[b]);
    double t1 = MPI_Wtime();
    // juntar todo en la matriz
    vector<string_view> pal;
    Resultado r;
    r.k = k;
    unir(k, [&](auto&& cb) {
        for (int b = 0; b < k; b++)
            for (auto& kv : mapas[b]) cb(string_view(kv.first), b, kv.second);
    }, pal, r.W);
    r.vocab.reserve(pal.size());
    for (auto& w : pal) r.vocab.emplace_back(w);
    S_cuenta = t1 - t0;
    S_une = MPI_Wtime() - t1;
    return r;
}

// ---------------------------------------------------------------------------
// Versión paralela con MPI. El resultado completo queda en 'res' del proceso 0.
// ---------------------------------------------------------------------------
static void bolsa_paralela(const vector<Libro>& libros, int rank, int q, Resultado& res) {
    int k = (int)libros.size();
    double t0 = MPI_Wtime();

    // Paso 1: repartir los pedazos de libros y contar. Aquí no se manda nada.
    vector<Tarea> tareas = construir_tareas(libros, q);
    vector<int> dueno = asignar_tareas(tareas, q);
    double t1 = MPI_Wtime();
    vector<unordered_map<string, int>> mapas(k);
    for (size_t t = 0; t < tareas.size(); t++)
        if (dueno[t] == rank)
            procesar_rango(libros[tareas[t].libro].ruta, tareas[t].ini, tareas[t].fin,
                           libros[tareas[t].libro].tam, mapas[tareas[t].libro]);
    double t2 = MPI_Wtime();

    // Paso 2: ver con qué letra empieza cada palabra para repartirlas entre los
    // procesos. Cada uno cuenta cuántas palabras tiene por letra inicial, y con
    // MPI_Allreduce se suman los de todos. Con eso se parte el abecedario en q
    // rangos que tengan más o menos las mismas palabras. bin2rank[c] dice qué
    // proceso se encarga de las palabras que empiezan con el byte c. Los rangos
    // van en orden (el proceso 0 la A, el último la Z), así al final el
    // orden alfabético sale solo.
    int hist[256] = {0}, ghist[256];
    for (int b = 0; b < k; b++)
        for (auto& kv : mapas[b]) hist[(unsigned char)kv.first[0]]++;
    MPI_Allreduce(hist, ghist, 256, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    long long total = 0;
    for (int c = 0; c < 256; c++) total += ghist[c];
    int bin2rank[256];
    long long acum = 0;
    for (int c = 0; c < 256; c++) {
        bin2rank[c] = total ? (int)min<long long>(q - 1, acum * q / total) : 0;
        acum += ghist[c];
    }
    double t3 = MPI_Wtime();

    // Paso 3: preparar lo que se le manda a cada proceso. Para cada destino se
    // arman dos listas: 'tx' con las palabras (cada una termina en '\0') y 'mt'
    // con pares (libro, cuenta) en el mismo orden. Después se juntan en un solo
    // arreglo para poder mandarlo con MPI_Alltoallv.
    vector<vector<char>> tx(q);
    vector<vector<int>> mt(q);
    for (int b = 0; b < k; b++)
        for (auto& kv : mapas[b]) {
            int d = bin2rank[(unsigned char)kv.first[0]];
            tx[d].insert(tx[d].end(), kv.first.begin(), kv.first.end());
            tx[d].push_back('\0');
            mt[d].push_back(b);
            mt[d].push_back(kv.second);
        }
    // sc_* = cuánto se manda a cada proceso, sd_* = dónde empieza en el arreglo
    vector<int> sc_t(q), sc_m(q), sd_t(q), sd_m(q);
    vector<char> stx;
    vector<int> smt;
    for (int d = 0; d < q; d++) {
        sc_t[d] = (int)tx[d].size(); sd_t[d] = (int)stx.size();
        sc_m[d] = (int)mt[d].size(); sd_m[d] = (int)smt.size();
        stx.insert(stx.end(), tx[d].begin(), tx[d].end());
        smt.insert(smt.end(), mt[d].begin(), mt[d].end());
    }
    double t4 = MPI_Wtime();
    // Primero se avisan los tamaños (cada quien necesita saber cuánto va a recibir)
    // y luego se mandan los datos. rc_* y rd_* son lo mismo que sc_* y sd_* pero
    // de lo que se recibe.
    vector<int> rc_t(q), rc_m(q), rd_t(q), rd_m(q);
    MPI_Alltoall(sc_t.data(), 1, MPI_INT, rc_t.data(), 1, MPI_INT, MPI_COMM_WORLD);
    MPI_Alltoall(sc_m.data(), 1, MPI_INT, rc_m.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int tot_t = 0, tot_m = 0;
    for (int d = 0; d < q; d++) {
        rd_t[d] = tot_t; tot_t += rc_t[d];
        rd_m[d] = tot_m; tot_m += rc_m[d];
    }
    vector<char> rtx(tot_t);
    vector<int> rmt(tot_m);
    MPI_Alltoallv(stx.data(), sc_t.data(), sd_t.data(), MPI_CHAR,
                  rtx.data(), rc_t.data(), rd_t.data(), MPI_CHAR, MPI_COMM_WORLD);
    MPI_Alltoallv(smt.data(), sc_m.data(), sd_m.data(), MPI_INT,
                  rmt.data(), rc_m.data(), rd_m.data(), MPI_INT, MPI_COMM_WORLD);
    double t5 = MPI_Wtime();

    // Paso 4: cada proceso ya tiene todos los datos de SUS palabras (de todos los
    // libros), así que las junta y las ordena él solo.
    vector<string_view> pal;
    vector<int> W;
    size_t n = rmt.size() / 2;
    unir(k, [&](auto&& cb) {
        size_t pos = 0;
        for (size_t t = 0; t < n; t++) {
            const char* w = &rtx[pos];
            size_t L = strlen(w);
            pos += L + 1;
            cb(string_view(w, L), rmt[2 * t], rmt[2 * t + 1]);
        }
    }, pal, W);
    double t6 = MPI_Wtime();

    // Paso 5: el proceso 0 recoge los pedazos de cada proceso. Como cada uno ya
    // trae su rango ordenado y ninguna palabra está en dos procesos, solo hay que
    // pegarlos uno tras otro.
    vector<char> vtx;     // las palabras de este proceso, separadas por '\0'
    for (auto& w : pal) {
        vtx.insert(vtx.end(), w.begin(), w.end());
        vtx.push_back('\0');
    }
    int cnt[2] = {(int)vtx.size(), (int)pal.size()};
    vector<int> todos(2 * (size_t)q);
    MPI_Gather(cnt, 2, MPI_INT, todos.data(), 2, MPI_INT, 0, MPI_COMM_WORLD);
    vector<int> ct(q), dt(q), cw(q), dw(q);
    vector<char> rvtx;
    vector<int> rW;
    int V = 0;
    if (rank == 0) {
        int st = 0, sw = 0;
        for (int r = 0; r < q; r++) {
            ct[r] = todos[2 * r];            dt[r] = st; st += ct[r];
            cw[r] = todos[2 * r + 1] * k;    dw[r] = sw; sw += cw[r];
            V += todos[2 * r + 1];
        }
        rvtx.resize(st);
        rW.resize(sw);
    }
    MPI_Gatherv(vtx.data(), cnt[0], MPI_CHAR, rvtx.data(), ct.data(), dt.data(), MPI_CHAR, 0,
                MPI_COMM_WORLD);
    MPI_Gatherv(W.data(), cnt[1] * k, MPI_INT, rW.data(), cw.data(), dw.data(), MPI_INT, 0,
                MPI_COMM_WORLD);
    if (rank == 0) {
        res.k = k;
        res.W = move(rW);
        res.vocab.clear();
        res.vocab.reserve(V);
        for (size_t pos = 0; pos < rvtx.size();) {
            res.vocab.emplace_back(&rvtx[pos]);
            pos += res.vocab.back().size() + 1;
        }
        double t7 = MPI_Wtime();
        P[0] = t1 - t0; P[1] = t2 - t1; P[2] = t3 - t2; P[3] = t4 - t3;
        P[4] = t5 - t4; P[5] = t6 - t5; P[6] = t7 - t6;
    }
}

// Espera a que todos los procesos lleguen, pero dormidos. Mientras el proceso 0
// corre la versión serial, los demás esperan aquí. Si esperaran normal (MPI_Barrier)
// estarían usando el procesador todo el tiempo y le quitarían velocidad a la
// medición serial.
static void esperar_suave() {
    MPI_Request req;
    MPI_Ibarrier(MPI_COMM_WORLD, &req);
    int listo = 0;
    while (!listo) {
        MPI_Test(&req, &listo, MPI_STATUS_IGNORE);
        if (!listo) this_thread::sleep_for(chrono::milliseconds(1));
    }
}

// ---------------------------------------------------------------------------
// Entrada y salida
// ---------------------------------------------------------------------------

// Lee el archivo de urls. Cada línea: <url> [nombre]
static vector<Libro> leer_urls(const string& archivo) {
    vector<Libro> libros;
    ifstream in(archivo);
    string linea;
    while (getline(in, linea)) {
        if (!linea.empty() && linea.back() == '\r') linea.pop_back();
        istringstream ss(linea);
        string url, nombre;
        ss >> url;
        if (url.empty() || url[0] == '#') continue;
        ss >> nombre;
        if (nombre.empty()) {  // si no trae nombre, se usa el final de la url sin la extensión
            string s = url.substr(url.find_last_of('/') + 1);
            nombre = s.substr(0, s.find_last_of('.'));
        }
        Libro l;
        l.url = url;
        l.nombre = nombre;
        l.ruta = "libros/" + nombre + ".txt";
        libros.push_back(l);
    }
    return libros;
}

// Baja un libro con curl. La página principal de Gutenberg (www.gutenberg.org)
// bloquea las descargas automáticas y contesta con error 503, así que además de
// la url que se dio se prueban otras direcciones del mismo libro en el espejo
// gutenberg.pglaf.org.
static bool descargar(const Libro& l) {
    vector<string> urls{l.url};
    // sacar el número del libro de la url
    string id;
    size_t p = l.url.find("/cache/epub/");
    if (p != string::npos) {
        size_t ini = p + 12;
        id = l.url.substr(ini, l.url.find('/', ini) - ini);
    } else {
        size_t q = l.url.rfind('/');           // .../1524/1524-0.txt  ->  id = 1524
        size_t r = l.url.find_first_of("-.", q + 1);
        if (q != string::npos && r != string::npos) id = l.url.substr(q + 1, r - q - 1);
    }
    if (!id.empty() && id.find_first_not_of("0123456789") == string::npos && id.size() > 1) {
        // en el espejo la carpeta son los dígitos del número menos el último: 1524 -> 1/5/2/
        string dir;
        for (size_t i = 0; i + 1 < id.size(); i++) { dir += id[i]; dir += '/'; }
        string base = "https://gutenberg.pglaf.org/" + dir + id + "/" + id;
        urls.push_back(base + "-0.txt");
        urls.push_back(base + ".txt");
        urls.push_back(base + "-8.txt");
    }
#ifdef _WIN32
    const string curl = "curl.exe";
#else
    const string curl = "curl";
#endif
    // se prueba una por una hasta que alguna funcione
    for (auto& u : urls) {
        string cmd = curl + " -L -f -s -S --connect-timeout 10 --max-time 60 -o \"" + l.ruta +
                     "\" \"" + u + "\"";
        if (system(cmd.c_str()) == 0 && tam_archivo(l.ruta) > 1000) return true;
    }
    return false;
}

// Saca el título del libro para imprimirlo (solo sirve para revisar que se bajó el correcto)
static string titulo(const string& ruta) {
    ifstream in(ruta, ios::binary);
    string linea;
    bool tras_inicio = false;
    for (int i = 0; i < 200 && getline(in, linea); i++) {
        while (!linea.empty() && (linea.back() == '\r' || linea.back() == ' ')) linea.pop_back();
        size_t p = linea.find("Title:");
        if (p != string::npos) return linea.substr(p + 7 > linea.size() ? linea.size() : p + 7);
        if (linea.find("*** START OF") != string::npos) { tras_inicio = true; continue; }
        if (tras_inicio && !linea.empty()) return linea;   // primera línea con texto después del encabezado
    }
    return "(sin titulo)";
}

// Guarda la matriz: primera fila con las palabras y luego un renglón por libro
static void escribir_csv(const string& archivo, const vector<Libro>& libros, const Resultado& r) {
    ofstream out(archivo, ios::binary);
    out << "documento";
    for (auto& w : r.vocab) out << ',' << w;
    out << '\n';
    size_t V = r.vocab.size();
    for (int b = 0; b < r.k; b++) {
        out << libros[b].nombre;
        for (size_t j = 0; j < V; j++) out << ',' << r.W[j * r.k + b];
        out << '\n';
    }
}

static double mediana(vector<double> v) {
    sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// ---------------------------------------------------------------------------
int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    int rank, q;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);   // qué proceso soy
    MPI_Comm_size(MPI_COMM_WORLD, &q);      // cuántos procesos somos

    if (argc < 3) {
        if (rank == 0)
            cerr << "Uso: mpiexec -n <procesos> " << argv[0]
                 << " <urls.txt> <salida.csv> [repeticiones] [--sin-descarga]\n";
        MPI_Finalize();
        return 1;
    }
    string archivo_urls = argv[1], salida = argv[2];
    int reps = 7;
    bool sin_descarga = false;
    for (int i = 3; i < argc; i++) {
        if (string(argv[i]) == "--sin-descarga") sin_descarga = true;
        else reps = max(1, atoi(argv[i]));
    }

    vector<Libro> libros = leer_urls(archivo_urls);
    if (libros.empty()) {
        if (rank == 0) cerr << "No hay URLs en " << archivo_urls << "\n";
        MPI_Finalize();
        return 1;
    }
    int k = (int)libros.size();

    // 1. Descargar los libros. Solo lo hace el proceso 0 y este tiempo no entra en
    //    la comparación serial vs paralelo.
    int ok = 1;
    double t_desc = 0;
    if (rank == 0) {
        fs::create_directories("libros");
        auto t0 = chrono::steady_clock::now();
        for (auto& l : libros) {
            if (sin_descarga && tam_archivo(l.ruta) > 1000) continue;
            if (!descargar(l)) { cerr << "Fallo la descarga de " << l.url << "\n"; ok = 0; }
        }
        t_desc = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    }
    // el Bcast avisa a todos si salió bien y también hace que esperen a que
    // termine la descarga
    MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!ok) { MPI_Finalize(); return 1; }
    long total = 0;
    for (auto& l : libros) { l.tam = tam_archivo(l.ruta); total += l.tam; }

    if (rank == 0) {
        printf("Procesos: %d | Libros (k): %d | Bytes totales: %ld | Descarga: %.2f s\n",
               q, k, total, t_desc);
        for (int b = 0; b < k; b++)
            printf("  [%d] %-32s %9ld bytes  %s\n", b, libros[b].nombre.c_str(), libros[b].tam,
                   titulo(libros[b].ruta).c_str());
    }

    // 2. Medir. Se corre varias veces la versión serial (solo el proceso 0) y la
    //    paralela (todos). La primera vuelta no se cuenta porque sirve para que
    //    los archivos ya estén en la memoria del sistema.
    vector<double> ts, tp;
    Resultado rs, rp;
    bool coincide = true;
    for (int rep = 0; rep <= reps; rep++) {
        double t_ser = 0;
        if (rank == 0) {
            double t0 = MPI_Wtime();
            rs = bolsa_serial(libros);
            t_ser = MPI_Wtime() - t0;
        }
        esperar_suave();

        MPI_Barrier(MPI_COMM_WORLD);   // que todos arranquen juntos
        double t0 = MPI_Wtime();
        bolsa_paralela(libros, rank, q, rp);
        double t_par = MPI_Wtime() - t0;   // el proceso 0 es el último en terminar

        if (rank == 0) {
            // las dos versiones tienen que dar exactamente la misma matriz
            if (rs.vocab != rp.vocab || rs.W != rp.W) coincide = false;
            if (rep > 0) { ts.push_back(t_ser); tp.push_back(t_par); }
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }

    // 3. Imprimir resultados y guardar el CSV
    if (rank == 0) {
        double ms = mediana(ts), mp = mediana(tp);
        double bs = *min_element(ts.begin(), ts.end()), bp = *min_element(tp.begin(), tp.end());
        size_t V = rp.vocab.size();
        escribir_csv(salida, libros, rp);
        printf("\nVocabulario (columnas): %zu | Matriz: %d x %zu | CSV: %s\n", V, k, V, salida.c_str());
        printf("Serial y paralela dan la misma matriz: %s\n", coincide ? "SI" : "NO");
        printf("Repeticiones medidas: %d (mas 1 de calentamiento)\n", reps);
        printf("Tiempo serial   (mediana): %.6f s   (mejor: %.6f s)\n", ms, bs);
        printf("Tiempo paralelo (mediana): %.6f s   (mejor: %.6f s)\n", mp, bp);
        printf("Speed-up   = %.3f   (mediana serial / mediana paralelo)\n", ms / mp);
        printf("Speed-up   = %.3f   (mejores tiempos)\n", bs / bp);
        printf("Eficiencia = %.3f   (speed-up / procesos)\n", (ms / mp) / q);
        if (getenv("BOLSA_PERFIL"))
            printf("PERFIL serial  [ms]: cuenta %.2f | une %.2f\n"
                   "PERFIL paralelo[ms]: reparto %.2f | cuenta %.2f | histograma %.2f | empaca %.2f | "
                   "alltoall %.2f | une(local) %.2f | junta(rank0) %.2f\n",
                   S_cuenta * 1e3, S_une * 1e3, P[0] * 1e3, P[1] * 1e3, P[2] * 1e3, P[3] * 1e3,
                   P[4] * 1e3, P[5] * 1e3, P[6] * 1e3);
        // esta línea la leen los scripts del experimento
        printf("RESULTADO,%d,%d,%ld,%zu,%.6f,%.6f,%.4f,%d\n", k, q, total, V, ms, mp, ms / mp,
               coincide ? 1 : 0);
    }
    MPI_Finalize();
    return coincide ? 0 : 2;
}
