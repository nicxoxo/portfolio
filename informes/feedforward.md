# Xarxa neuronal en paral·lel: OpenMP, MPI i OpenACC

*Sergi Palau Travé i Nicolás Merayo Martos. Computació d’Altes Prestacions, UAB, 2026-27.*

*Aquest document reuneix els informes de les tres parts del projecte. En totes tres paral·lelitzem l’entrenament de la mateixa xarxa neuronal, programada en C, que reconeix dígits escrits a mà.*

*Cada part té el seu temps de referència, ja que canvien el maquinari i la versió de partida: 40,29 s a OpenMP, 41,24 s i 11,62 s a MPI (un procés, segons el node) i 4,90 s a OpenACC. Per tant, les acceleracions no es poden comparar directament entre parts.*

## Part 1. OpenMP

[Codi a la branca main](https://github.com/NIU1752648/altes-prestacions-feedforward/tree/main)

### Introducció

L’objectiu principal d’aquesta pràctica és paral·lelitzar l’apartat de entrenament d’una xarxa neuronal de tipus *FeedForward Neural Network* programada en llenguatge C, on ens centrarem en el model de programació en memòria compartida OpenMP

Aquesta xarxa neuronal té el propòsit de classificar i reconèixer patrons en imatges de dígits escrits a mà del 0 al 9, extretes d’un dataset.

Per a compilar el programa en C, utilitzem el compilador gcc, afegint-hi la flag -fopenmp per a habilitar les regions paral·leles d’OpenMP. Ara bé, la compilació s’automatitza conjuntament dins de l’script d’enviament al gestor de tasques del servidor. Això garanteix que el codi es compili directament al node de còmput del servidor configurat amb la mateixa arquitectura expressament per a garantir una mesura correcta del temps d’execució.

Aleshores, a l’hora de executar només cal executar la comanda `sbatch seq.sub` i quan el treball es finalitzi correctament es desarà automàticament la sortida del programa en un fitxer **.out**. Així mateix, hem volgut gestionat un directori auxiliar de logs per a poder desar i gestionar els diferents resultats obtinguts durant el procés de paral·lelització de les funcions.

### Estratègia de Paral·lelització

Per a començar amb el procés de paral·lelització de la secció de l’entrenament de la xarxa neuronal (`training.c`) s’ha seguit una estratègia incremental analitzant la dependència de les dades. L’ordre de desenvolupament s’ha estructurat progressivament: des de les funcions pures i independents (`init_deltas()` i `update_weights()`), passant pel còmput de les activacions (`forward_prop()`), fins a abordar la retropropagació de l’error (`back_prop()`)

Per determinar si val la pena paral·lelitzar una funció o secció de codi, s’ha de analitzar el seu cost computacional en relació amb el sobrecost (overhead) d’OpenMP. Quan una funció o bucle té una càrrega de treball molt petita, el temps que necessita una infraestructura de paral·lelització supera el temps que necessita  un únic nucli de la CPU per a executar tot el comput. En aquests casos, com per exemple a la funció `compute_loss()` val més la pena mantenir la seva execució 100% seqüencial. Així mateix, en certes funcions no es idoni paral·lelitzar tota la funció, poden haver bucles on no valgui la pena fer-ho d’una forma paral·lela.

#### `init_deltas()`

Aquesta funció s’encarrega de posar a zero els vectors dels acumuladors de biaix i les matrius dels acumuladors de pesos, això per a totes les capes de la xarxa. Com que no existeix cap mena de dependencia de les dades, tot treballarà independentment. Ja que el bucle extern només recorre les capes de la xarxa,dins de la regió de omp designada només paral·litzem els for’s interns.

```c
void init_deltas() {
    int i, j;
    #pragma omp parallel private(i, j)
    for (i = 0; i < num_layers - 1; i++) {
        #pragma omp for schedule(static)
        for (j = 0; j < num_neurons[i]; j++)
            lay[i].dbias[j] = 0.0;

        #pragma omp for schedule(static)
        for (j = 0; j < num_neurons[i + 1] * num_neurons[i]; j++)
            lay[i].dw[j] = 0.0;
    }
}
```

#### `update_weights()`

En aquesta funció ajusta els pesos i els biaixos de la xarxa aplicant els canvis calculats, multiplicats per la velocitat d’aprenentatge. Com que l’actualització en cada pas depèn únicament del seu propi valor i del corresponent delta, per la qual cosa no hi ha cap mena de dependència entre les dades.

Aleshores, creem una regió paral·lela, deixant completament seqüencial el bucle extern, i simplement paral·lelitzem els interns on hi ha el gruix del treball.
En el càlcul de la matriu de pesos s’aplica la clàusula *collapse(2)* sobre els bucles niats, fusionant els dos bucles per a que es reparteixi un sol espai de iteracions entre fils.

```c
void update_weights(void) {

    #pragma omp parallel
    for (int i = 0; i < num_layers - 1; i++) {

        #pragma omp for collapse(2) schedule(static)
        for (int j = 0; j < num_neurons[i + 1]; j++)
            for (int k = 0; k < num_neurons[i]; k++)  // Update Weights
                lay[i].out_weights[j * num_neurons[i] + k] =
                    (lay[i].out_weights[j * num_neurons[i] + k]) -
                    (alpha * lay[i].dw[j * num_neurons[i] + k]);

        #pragma omp for schedule(static)
        for (int j = 0; j < num_neurons[i]; j++)  // Update Bias
            lay[i].bias[j] = lay[i].bias[j] - (alpha * lay[i].dbias[j]);
    }
}
```

#### `forward_prop()`

La funció s’encarrega de prendre la imatge de entrada per totes les capes de la xarxa per obtenir la resposta predita.

El primer canvi és simple, vam afegir una directriu `parallel for` al bucle interior sobre els indexs $j$. El codi resultant és:

```c
  for (int i = 1; i < num_layers; i++) {
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < num_neurons[i]; j++) { ... }
  }
```

Aquesta era la opció més intuïtiva havent observat el comportament de la funció. Si paral·lelitzàvem el bucle sobre les $i$, és a dir, sobre les capes de la xarxa, obteníem una precisió molt dolenta, això és d’esperar ja que per processar una capa es necessiten els resultats de l’anterior. Com cada thread està editant una posició diferent de la memòria, no tenim condicions de carrera.

En el darrer canvi, movem la directriu `parallel` al bucle superior, així només es crida un cop, en comptes de per cada capa. Això fa que cridem menys cops a els fils per separar el procés i ajuntar-los després. La paral·lelització es fa sobre els índex $i$, `omp for` crea una barrera implícita que separa dues capes del `parallel`, bàsicament establint el ordre que han de respectar els fils.
També declarem variables locals dins el bucle sobre les $i$, així cada thread té la seva copia. Per últim, afegim la directriu `reduction` per mantenir els resultats de la suma que es fa al bucle sobre les $k$ en un registre del processador. Alhora evitem que s’escrigui tants cops a memòria compartida innecessàriament. Observem el codi:

```c
void forward_prop() {
    #pragma omp parallel
    for (int i = 1; i < num_layers; i++) {
        const int n_previous = num_neurons[i - 1];
        const float *actv_previous = lay[i - 1].actv;
        const float *w = lay[i - 1].out_weights;

        #pragma omp for schedule(static)
        for (int j = 0; j < num_neurons[i]; j++) {
            const float *w_row = &w[j * n_previous];
            float sum = lay[i].bias[j];
            #pragma omp simd reduction(+:sum)
            for (int k = 0; k < n_previous; k++)
                sum += w_row[k] * actv_previous[k];
            lay[i].z[j] = sum;
            if (i < num_layers - 1) lay[i].actv[j] = (sum < 0) ? 0 : sum;
            else lay[i].actv[j] = 1 / (1 + exp(-sum));
        }
    }
}
```

A més a més, podem aprofitar que estem fent sumes parcials per cridar la vectorització de la operació del bucle $k$ amb SIMD. En altres paraules, la vectorització del producte escalar de `w_row` i `lay[i-1].actv`.

#### `back_prop()`

Aquest mètode compara la resposta obtinguda de forward prop amb la real i actualitza els pesos i el bias segons els resultats. Ha estat la més difícil de paral·lelitzar i la que més millores de rendiment ha obtingut.

Amb una observació inicial, trobem que el bucle presenta una possible condició de carrera amb l’accés a `lay[i-1].dactv[k]`, ja que cada iteració de $i$ i $j$ opera sobre tots els valors del vector amb índexs $k$. Després de provar afegint `atomic` o `critical`, el rendiment no millora, ja que tots els fils esperen per accedir al mateix vector. Per tant, creem una copia per a cada fil i afegim un `reduction`, al final del bucle, les copies de cada thread es sumen. Per al `reduction`, com `dactv` és un punter, afegim també una copia de la longitud del vector com a argument.

```c
void back_prop() {
  ...
  // Hidden Layers
  for (int i = num_layers - 2; i > 0; i--) {
        float *dactv_previous = lay[i - 1].dactv;
        int n_previous = num_neurons[i - 1];

        if ( i > 1 )
            for (int k = 0; k < num_neurons[i - 1]; k++)
                lay[i - 1].dactv[k] = 0;

        #pragma omp parallel for schedule(static) reduction(+:dactv_previous[:n_previous]) // punter + longitud del vector
        for (int j = 0; j < num_neurons[i]; j++) {
            lay[i].dz[j] = (lay[i].z[j] >= 0) ? lay[i].dactv[j] : 0;

            for (int k = 0; k < num_neurons[i - 1]; k++) {
                lay[i - 1].dw[j * num_neurons[i - 1] + k] +=
                    lay[i].dz[j] * lay[i - 1].actv[k];

                if (i > 1)
                    dactv_previous[k] +=
                        lay[i - 1].out_weights[j * num_neurons[i - 1] + k] *
                        lay[i].dz[j];
            }
            lay[i].dbias[j] += lay[i].dz[j];
        }
    }
  }
```

Més endavant observem com la iteració $i=1$ no necessita accés a `dactv`. Per tant podem separar aquesta iteració i treure el `reduction`, evitant copiar un vector de grans dimensions a cada thread. També, com hem tret el `if`, podem vectoritzar amb SIMD el bucle sobre $k$. Declarem `dz` constant perquè així es llegeix i s’escriu un sol cop, en comptes de carregar de `lay[i].dz[j]` per cada $k$.

```c
// Hidden Layers
for (int i = num_layers - 2; i > 1; i--) { // fins a capa 2 només
    float *dactv_previous = lay[i - 1].dactv;
    const int n_previous = num_neurons[i - 1];
    const float *actv_previous = lay[i - 1].actv;
    for (int k = 0; k < n_previous; k++) dactv_previous[k] = 0;

    #pragma omp parallel for schedule(static) reduction(+: dactv_previous[:n_previous])
    for (int j = 0; j < num_neurons[i]; j++) {
        const float dz = (lay[i].z[j] >= 0) ? lay[i].dactv[j] : 0;
        float *dw_row = &lay[i - 1].dw[j * n_previous];
        const float *w_row = &lay[i - 1].out_weights[j * n_previous];
        lay[i].dz[j] = dz;
        #pragma omp simd
        for (int k = 0; k < n_previous; k++) {
            dw_row[k] += dz * actv_previous[k];
            dactv_previous[k] += w_row[k] * dz;
        }
        lay[i].dbias[j] += dz;
    }
}
// Capa 1
{
    const int n_previous = num_neurons[0];
    const float *actv_previous = lay[0].actv;
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < num_neurons[1]; j++) {
        const float dz = (lay[1].z[j] >= 0) ? lay[1].dactv[j] : 0;
        float *dw_row = &lay[0].dw[j * n_previous];
        lay[1].dz[j] = dz;
        #pragma omp simd
        for (int k = 0; k < n_previous; k++)
            dw_row[k] += dz * actv_previous[k];
        lay[1].dbias[j] += dz;
    }
}
```

#### Notes

En tot els bucles paral·lelitzats s’ha fet servir `schedule(static)`. Aquesta decisió ha estat ja que gairebé tots els bucles sobre les $j$ tenen el mateix cost, totes recorren vectors de la mateixa longitud, per tant, no tenia sentit repartir la càrrega de treball d’una altra forma perquè ja estava balancejada. `static` també ens ofereix avantatges, la repartició es fa amb una sola crida al *scheduler* i ens evita mantenir una cua de tasques innecessària, la memòria a cada fil s’assigna en blocs continus, així és més probable que s’aprofiti el *cache*.

### Anàlisi de rendiment

A continuació, presentem l’acceleració i l’eficiència obtingudes després d’aplicar tots els canvis. Mostrem primer els resultats del programa per a cada nombre de fils, amb i sense SIMD. Ambdues versions es compilen amb `-Ofast -fopenmp -march=native`. A la versió només amb OpenMP (OMP) afegim el flag `-fno-tree-vectorize` a GCC per evitar la vectorització, i vam comprovar amb `-fopt-info-vec-optimized` que no es vectoritza cap bucle. A la versió amb SIMD compilem amb `-DUSE_SIMD`, que activa les directives `omp simd`, i deixem la vectorització automàtica de GCC habilitada.

Per a l’acceleració prenem com a temps de referència el de la versió seqüencial original, $T_{\text{seq}} = 40.288796$ s. Per a l’eficiència, en canvi, prenem com a referència el temps del nostre codi amb un sol fil, $T_1 = 32.49$ s amb OMP i $T_1 = 31.45$ s amb SIMD, de manera que l’eficiència només mesura el que perdem en paral·lelitzar.

| Versió | Fils | Execucions | $\mu_t$ | $\min t$ | $\max t$ | $\sigma_t$ | $S(n)$ | $E(n)$ | $\min C$ | $\max C$ |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| OMP | 1 | 10 | 32,4872 | 31,7042 | 33,6010 | 0,6371 | 1,24 | 1,000 | 928 | 928 |
| OMP | 2 | 10 | 16,3281 | 16,0438 | 16,8284 | 0,2546 | 2,47 | 0,995 | 928 | 928 |
| OMP | 4 | 10 | 8,3813 | 8,3442 | 8,4506 | 0,0297 | 4,81 | 0,969 | 927 | 930 |
| OMP | 6 | 10 | 5,9557 | 5,9299 | 5,9973 | 0,0187 | 6,76 | 0,909 | 928 | 929 |
| OMP | 12 | 10 | 4,2978 | 4,1532 | 4,4383 | 0,1222 | 9,37 | 0,630 | 927 | 930 |
| SIMD | 1 | 10 | 31,4473 | 30,7002 | 32,7609 | 0,7101 | 1,28 | 1,000 | 929 | 929 |
| SIMD | 2 | 10 | 15,7541 | 15,5722 | 16,5349 | 0,3103 | 2,56 | 0,998 | 929 | 929 |
| SIMD | 4 | 10 | 8,0838 | 8,0440 | 8,1753 | 0,0383 | 4,98 | 0,973 | 928 | 929 |
| SIMD | 6 | 10 | 5,7848 | 5,7627 | 5,8064 | 0,0131 | 6,96 | 0,906 | 927 | 930 |
| SIMD | 12 | 10 | 4,0506 | 4,0043 | 4,2197 | 0,0632 | 9,95 | 0,647 | 925 | 929 |

On: $\mu$ denota la mitjana, $\sigma$ denota la desviació estàndard, $S(n)$ denota l’acceleració per $n$ fils, $E(n)$ denota l’eficiència per $n$ fils i $C$ denota el nombre d’encerts del programa.

Visualitzem primer el temps contra el nombre de fils:

![Temps d’execució respecte al nombre de fils](img/f1.webp)

En aquesta figura s’observa el temps d’execució en segons respecte al nombre de fils utilitzats, en comparació amb la corba teòrica ideal. El temps d’execució disminueix ràpidament des dels 40,29 s seqüencials fins als 32,49 s amb OMP i 31,45 s amb SIMD utilitzant un sol fil, i fins als 16,33 s i 15,75 s respectivament amb 2 fils, assolint el mínim fent servir 12 fils amb 4,30 s purament amb OMP i 4,05 s amb la complementació del SIMD. La versió amb SIMD és sempre més ràpida que la d’OMP, entre un 3% i un 6% segons el nombre de fils, i la diferència més gran és la de 12 fils, on s’estalvien 0,25 s.

Observem l’acceleració i l’eficiència versus el nombre de fils:

![Acceleració respecte al nombre de fils](img/f2.webp)

![Eficiència respecte al nombre de fils](img/f3.webp)

En aquestes figures comparem per un cantó l’acceleració obtinguda, on es pot observar com en configuracions amb pocs fils (fins a 6) les corbes d’acceleració se situen per sobre de la línia ideal teòrica. Aquest comportament no s’explica per la paral·lelització, sinó perquè el nostre codi ja amb un sol fil és 1,24 vegades (OMP) i 1,28 vegades (SIMD) més ràpid que el seqüencial original, ja que s’han reestructurat els bucles de les funcions i probablement també hi influeixen les opcions de compilació. Per això l’acceleració amb pocs fils ja surt per sobre de $n$ i no es pot interpretar com una acceleració superlineal.

Amb 12 fils l’acceleració arriba a 9,95x amb SIMD i 9,37x amb OMP, i es situa per sota de la línia ideal teòrica, com és lògic. Aquests són els valors màxims que hem mesurat, i no podem assegurar que s’estabilitzin, ja que no hem provat amb més de 12 fils.

I per l’altre cantó parlem de l’eficiència, calculada a partir del temps del nostre codi amb un sol fil. A mesura que augmentem el nombre de fils, l’eficiència decau lleugerament fins a un 99,5% amb OMP i un 99,8% amb SIMD per a 2 fils, un 96,9% i un 97,3% per a 4 fils, i un 90,9% i un 90,6% per a 6 fils. Amb 12 fils cau fins a un 63,0% amb OMP i un 64,7% amb SIMD. Aquesta pèrdua d’eficiència s’explica pel cost de gestionar i sincronitzar els 12 fils (cada `omp for` acaba amb una barrera implícita, i el `reduction` de `back_prop()` ha de crear i sumar una còpia privada del vector per a cada fil), per les parts que es mantenen seqüencials, com la capa de sortida, i per la possible aparició de colls d’ampolla en els càlculs. No hem mesurat quina d’aquestes causes pesa més.

Pel que fa a la correcció, el nombre d’encerts varia entre 925 i 930 sobre 946, mentre que el programa seqüencial en fa 929. Amb 1 i 2 fils el resultat és sempre el mateix, i la variació apareix amb més fils. Això és d’esperar, ja que l’ordre en què el `reduction` suma les còpies privades no està especificat i les sumes de nombres reals no són associatives, de manera que cada execució acumula errors d’arrodoniment lleugerament diferents. Aquesta diferència és petita i no afecta les conclusions.

En conclusió, s’ha demostrat que la paral·lelització proposada redueix dràsticament el temps total d’entrenament (de 40,29 s a 4,05 s). Encara que fent servir 12 fils s’assoleix el temps mínim, també comporta una pèrdua important en l’eficiència del treball: amb 6 fils s’assoleix una eficiència d’un 90,6% i una acceleració de 6,96x, mentre que passar a 12 fils només redueix el temps 1,43 vegades més i fa caure l’eficiència fins a un 64,7%. Podem especular que amb un nombre de fils intermedi entre 6 i 12 trobaríem el millor compromís, però no ho hem comprovat.

### Problemes trobats

En el procés de paral·lelització de les funcions han sorgit diversos problemes amb els quals hem hagut de lidiar. Durant el desenvolupament de la pràctica, va ser una bona decisió haver descartat la paral·lelització dels bucles externs, que només recorren les capes de la xarxa neuronal, a causa de la dependència de les dades. No és possible fer els càlculs d’una capa sense haver completat la totalitat dels de la capa anterior.

D’altra banda, es va observar que intentar paral·lelitzar la capa de sortida `//Output Layer` de la funció `back_prop()` provocava un augment del temps d’execució. Aquesta capa només disposa de 10 neurones (una per cada dígit del 0 al 9) i repartir-ne la feina entre 12 fils generava un sobrecost de sincronització i gestió molt superior a les poques operacions requerides pels càlculs. Aleshores, vam decidir mantenir aquesta capa de sortida totalment seqüencial i centrar els recursos en les capes ocultes, on hi ha el gran volum de càlculs.

Un altre aspecte rellevant va ser que, a la funció `back_prop()`, vam identificar una condició de carrera en acumular els deltes de les capes anteriors, ja que diversos fils intenten editar simultàniament les mateixes posicions de memòria. Per això, inicialment vam pensar a utilitzar les directives `atomic` o `critical`, però van resultar ser ineficients. Això va acabar generant un fort coll d’ampolla en el càlcul dels deltes que augmentava el temps d’execució. Llavors vam acabar optant per la clàusula `reduction()`, assignant una còpia privada del vector a cada fil, evitant bloquejos, i al final se sumen totes en el vector original.

### Ús de Intel·ligència Artificial

Per tal de mantenir total transparència, estem obligats a documentar els àmbits pertinents on s’han fet servir models de llenguatge o altres eines d’intel·ligència artificial per a la realització d’aquest projecte:

- Per a la recerca d’altres formes de paral·lelització no natives de OpenMP, tot i estar habilitades per la llibreria, com ara bé les instruccions SIMD. Així com opcions per a desactivar dites opcions alternatives de paral·lelització, amb la finalitat de fer una comparativa justa de les capacitats de OpenMP pel seu compte.

- Per a generar scripts que processin els arxius de sortida de SLURM, en format .out per a generar un conjunt de dades més fàcil de treballar.

- Per a crear scripts en Python que generin gràfics complementaris amb les dades de sortida de SLURM, incloent la evolució del temps de execució i les corbes d’acceleració i eficiència.

## Part 2. MPI

[Codi a la branca mpi](https://github.com/NIU1752648/altes-prestacions-feedforward/tree/mpi)

### Introducció

Aquesta pràctica representa la continuació del projecte d’optimització de l’entrenament d’una xarxa neuronal FeedForward programada en C per al reconeixement de dígits manuscrits del 0 al 9. Si bé en la primera pràctica es va abordar mitjançant memòria compartida amb OpenMP paral·lelitzant els càlculs interns de l’entrenament, en aquesta segona pràctica treballarem amb un model de memòria distribuïda utilitzant MPI.

Adaptem l’enfocament a paral·lelitzar ara un gruix de dades més gran, on cada procés MPI treballa amb una fracció dels patrons de cada batch i sincronitza els resultats mitjançant comunicacions col·lectives.

### Estratègia de Paral·lelització

S’ha triat una paral·lelització de gra gruixut, és a dir, es prioritza una quantitat de càlcul major entre dues comunicacions. Dins del context de la xarxa neuronal, s’ha diferenciat entre les porcions de càlcul: epochs, batch i patró. Dels tres hem optat per paral·lelitzar els batches ja que no canviava el algorisme darrere el model.

#### Comunicació

Entre processos no es comunica el dataset, es llegeix del sistema d’arxius compartit.
El que sí es comuniquen són els vectors dw i dbias, a cada batch, i la loss, a cada epoch.
Aquest és el mínim de comunicació necessària per mantenir el funcionament original del programa.

#### Profiling

S’han afegit diferents punts de temps per cronometrar el impacte de cada secció en el temps total d’execució, s’han diferenciat entre les següents seccions: load, compute, wait, comm, comm_dw0, comm_rest, update i test. Corresponen a les diferents parts del main:

- Càrrega del dataset
- Còmput del batch
- Barrera
- Actualització d’error
- Comunicació
  - `dw[0]`
  - resta dels vectors
- Prova del model

Vegeu el macro que s’ha definit per al profiling de les seccions:

```c
#ifdef PROFILE
enum { T_LOAD, T_COMPUTE, T_WAIT, T_COMM, T_COMM_DW0, T_COMM_REST, T_UPDATE, T_TEST, T_NUM };
static const char* t_names[T_NUM] = {"load", "compute", "wait", "comm", "comm_dw0", "comm_rest", "update", "test"};
static double t_acc[T_NUM] = {0};
#define TIC(v) double v = MPI_Wtime()
#define TOC(fase, v) t_acc[fase] += MPI_Wtime() - (v)
#else
#define TIC(v)
#define TOC(fase, v)
#endif
```

S’activa el profiling amb el flag -DPROFILE a mpicc.

#### Compilació i Execució

Vegeu els slurm jobs a `MPI_nodo.sub` i `MPI_new-nodo.sub`.

S’han creat dos jobs diferents per als clústers nodo.q i new-nodo.q amb una diferència en la comanda mpirun.

La diferència és que per nodo.q s’ha fixat la distribució dels processos entre sockets i cores amb els flags `--map-by socket --bind-to core`, aquesta configuració ha mostrat millor rendiment en el temps de càlcul que la predeterminada, com es pot observar a la següent figura:

![P = 2: col·locació per defecte contra la definitiva](img/f4.webp)

A la següent taula es poden observar les combinacions de col·locacions que hem provat:

| Node | `--map-by` | `--bind-to` | Sockets 0/1 | Exec. | Temps (s) | `compute` | `comm` |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| nodo.q | per defecte | per defecte | 3/3 | 3 | 18,96 | 10,35 | 5,31 |
| nodo.q | `socket` | `core` | 3/3 | 3 | 18,16 | 9,81 | 5,10 |
| nodo.q | `socket` | `socket` | 3/3 | 3 | 18,68 | 10,26 | 5,19 |
| nodo.q | `core` | `none` | sense fixar | 3 | 18,81 | 10,53 | 4,80 |
| nodo.q | `core` | `core` | 6/0 | 3 | 26,24 | 14,57 | 6,70 |
| nodo.q | `core` | `socket` | 6/0 | 3 | 25,47 | 14,08 | 6,61 |
| new-nodo.q | per defecte | per defecte | 3/3 | 3 | 3,76 | 1,95 | 1,16 |
| new-nodo.q | `socket` | `core` | 3/3 | 3 | 3,75 | 1,87 | 1,23 |
| new-nodo.q | `socket` | `socket` | 3/3 | 3 | 3,69 | 1,90 | 1,15 |
| new-nodo.q | `core` | `none` | sense fixar | 3 | 3,69 | 1,92 | 1,12 |
| new-nodo.q | `core` | `core` | 6/0 | 3 | 4,11 | 2,03 | 1,09 |
| new-nodo.q | `core` | `socket` | 6/0 | 3 | 4,17 | 2,10 | 1,09 |

*Col·locació dels processos amb P = 6. La columna de sockets surt de* `--report-bindings`.

La millora en nodo.q amb la configuració òptima ve donada pel fet que reduïm la contenció de memòria, és a dir, el nombre de processos accedint a la mateixa memòria per cada socket.

#### Canvis al codi

Inicialitzem el procés MPI amb:

```c
...
#include <mpi.h>

int rank = 0;
int size = 1;
...
int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank); // Canvis
    MPI_Comm_size(MPI_COMM_WORLD, &size);
```

Obtenim el rank de cada procés i el nombre de processos.

Per cada batch, fem que cada procés tracti 1/size patrons començant per rank.

```c
void train_neural_net() {
    ...
    for (int it = 0; it < num_epochs; it++) {
        ...
        for (int nb = 0; nb < num_training_patterns/batch_size; nb++) {
          ...
          for (int i = nb*batch_size + rank; i < (nb+1)*batch_size; i += size) { // Canvi
            ...
          } // Fi bucle patrons
          ...

          for (int l = 0; l < num_layers - 1; l++) { // Nou
                int nw = num_neurons[l + 1] * num_neurons[l];
                int nbias = num_neurons[l + 1];

                MPI_Allreduce(MPI_IN_PLACE, lay[l].dw, nw, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);

                MPI_Allreduce(MPI_IN_PLACE, lay[l + 1].dbias, nbias, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
          } // Fi bucle communicació
          ...
        } // Fi bucle batch
        ...
        float global_loss = 0.0; // Nou
        MPI_Reduce(&loss, &global_loss, 1, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);
```

Fem la reducció dels valors processats amb MPI_ALLreduce, MPI_IN_PLACE fa que es sumi a totes les copies del vector entre tots els processos, així cada procés pot fer update_weights sense tenir conflictes. Al final del batch acumulem la loss amb MPI_Reduce, aquí només ho necessita el procés mestre.

### Anàlisi de rendiment

Per a estudiar i analitzar els resultats experimentals obtinguts en l’execució del programa s’han dut a terme diferents proves variant el nombre de processos i avaluant el comportament en els dos entorns del clúster ( `node.q` i `new_node.q` ).

Aquests dos entorns es diferencien per les especificacions en el hardware de cadascun dels clústers, vegeu la següent taula:

| Característica | nodo.q | new-nodo.q |
|:--|:-:|:-:|
| Processador | AMD Opteron(tm) Processor 4180 | Intel(R) Xeon(R) Gold 5416S |
| Sockets | 2 | 2 |
| Nuclis per socket | 6 | 16 |
| Fils per nucli | 1 | 2 |
| Nodes NUMA | 2 | 2 |
| L2 per nucli | 512K | 2048K |
| L3 per socket | 6144K | 30720K |
| Xarxa | 2 x 1 Gb/s Ethernet | 2 x 1 Gb/s Ethernet |

*Maquinari dels nodes de càlcul de cada cua* (`lscpu`, `lstopo`, `ip`)*.*

Degut a aquestes especificacions observem millors rendiments a new-nodo.q respecte nodo.q. Els processadors són més moderns, amb diferents freqüències de rellotge i possibilitat de més fils per nucli que l’anterior, a més presenta un major cache L3, tot això farà que el programa en general s’executi més ràpidament.

Cal notar que breument es va considerar repartir el treball entre dos nodes d’un mateix clúster, però el hardware de la xarxa d’internet creava un coll d’ampolla massa gran com per compensar repartir la feina d’aquesta forma. Vam especular que el temps d’espera entre comunicacions creixeria molt més ràpidament respecte al que ja estàvem fent.

Hem avaluat el rendiment a partir de diferents mètriques: el Temps d’execució mitjà, el SpeedUp  $S(P) = T(1) / T(P)$ i l’Eficiència $E(P) = S(P) / P$. Per altra banda, també hem mirat el rendiment i nombre de encerts en el procés de entrenament de la xarxa neuronal per a validar que es manté després de paral·lelitzar.

| Node | n | Execucions | $\mu_t$ (s) | $\min t$ | $\max t$ | $\sigma_t$ | $S(n)$ | $E(n)$ | $\min C$ | $\max C$ |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| nodo.q | 1 | 3 | 41,2369 | 39,8086 | 43,1754 | 1,7404 | 1,00 | 1,000 | 929 | 929 |
| nodo.q | 2 | 5 | 23,3238 | 22,7433 | 24,2283 | 0,6617 | 1,77 | 0,884 | 925 | 925 |
| nodo.q | 4 | 5 | 18,8946 | 18,6890 | 19,5807 | 0,3841 | 2,18 | 0,546 | 929 | 929 |
| nodo.q | 6 | 5 | 18,3329 | 18,0200 | 19,1145 | 0,4690 | 2,25 | 0,375 | 928 | 928 |
| nodo.q | 12 | 5 | 21,9398 | 20,8141 | 22,5302 | 0,6678 | 1,88 | 0,157 | 928 | 928 |
| new-nodo.q | 1 | 3 | 11,6213 | 11,4875 | 11,8157 | 0,1723 | 1,00 | 1,000 | 930 | 930 |
| new-nodo.q | 2 | 5 | 6,2026 | 6,1856 | 6,2235 | 0,0152 | 1,87 | 0,937 | 928 | 928 |
| new-nodo.q | 4 | 5 | 3,8470 | 3,8174 | 3,8677 | 0,0223 | 3,02 | 0,755 | 929 | 929 |
| new-nodo.q | 6 | 5 | 3,5567 | 3,5222 | 3,5990 | 0,0296 | 3,27 | 0,545 | 928 | 928 |
| new-nodo.q | 12 | 5 | 3,7175 | 3,6979 | 3,7355 | 0,0171 | 3,13 | 0,261 | 929 | 929 |

*Temps d’execució, acceleració i eficiència. C són els encerts del test (sobre 946).*

![Temps mitjà d’execució respecte al nombre de processos](img/f5.webp)

![Acceleració respecte al nombre de processos](img/f6.webp)

![Eficiència respecte al nombre de processos](img/f7.webp)

S’observa com el temps total d’execució disminueix de manera notable a mesura que augmentem el nombre de processos ($P$), tant a `node.q` com a `new_node.q`. També veiem que els encerts del model sobre els 946 patrons de test es mantenen estables entre 925 i 930 en totes les configuracions i nodes provats (respecte als 929 del cas seqüencial de referència),  fet que confirma que la paral·lelització preserva la precisió i el comportament de la xarxa neuronal.

Per altra banda, en augmentar el nombre de processos ($P$), el factor de Acceleració o SpeedUp creix positivament, s’observa un punt de mínim en el temps d’execució (i màxim SpeedUp) amb $n = 6$ processos, assolint un temps de 18.33 s (amb un SpeedUp de 2.25x) a nodo.q i de 3.56 s (SpeedUp de 3.27x) a new-nodo.q. A partir de aquí, augmentar el nombre de processos no només no millora el rendiment, sinó que s’observa una petita degradació del temps total. Això es deu al fet que hi ha una sobrecàrrega excessiva de comunicació.

Pel que fa a l’Eficiència, a `new-nodo.q` s’aprecia clarament que la caiguda de rendiment no prové del codi de càlcul en si, sinó de l’overhead de comunicació. L’eficiència calculada només tenint en compte la fase de càlcul es manté per sobre del 90% fins a $P = 12$, mentre que l’eficiència total cau fins a un 26%. A `nodo.q`, en canvi, observem que la fase de càlcul també perd eficiència, fins a un 46% amb $P = 12$, i a això s’hi ha d’afegir el pes de la comunicació a cada batch, que creix a mesura que augmenta $P$.

Per tal d’entendre on es consumeix el temps de còmput i quin és l’impacte de les comunicacions aquesta taula mostra el desglossament temporal de cadascuna de les fases del programa:

| Node | P | compute | compute màx. | wait | comm | comm dw0 | comm rest | update | test | comm per batch (ms) | comm rest (%) |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| nodo.q | 1 | 39,87 | 39,87 | 0,00 | 0,00 | 0,00 | 0,00 | 0,34 | 1,00 | 0,0 | — |
| nodo.q | 2 | 20,24 | 20,31 | 0,09 | 1,44 | 1,15 | 0,29 | 0,51 | 1,01 | 3,8 | 20,0% |
| nodo.q | 4 | 13,95 | 14,51 | 0,59 | 2,47 | 1,99 | 0,48 | 0,86 | 1,01 | 6,5 | 19,5% |
| nodo.q | 6 | 9,93 | 10,73 | 0,82 | 5,11 | 4,00 | 1,11 | 1,21 | 1,15 | 13,5 | 21,8% |
| nodo.q | 12 | 7,22 | 8,17 | 1,12 | 9,53 | 7,44 | 2,09 | 2,48 | 1,52 | 25,1 | 21,9% |
| new-nodo.q | 1 | 11,21 | 11,21 | 0,00 | 0,00 | 0,00 | 0,00 | 0,09 | 0,31 | 0,0 | — |
| new-nodo.q | 2 | 5,54 | 5,56 | 0,02 | 0,22 | 0,18 | 0,04 | 0,09 | 0,31 | 0,6 | 18,0% |
| new-nodo.q | 4 | 2,78 | 2,91 | 0,14 | 0,51 | 0,40 | 0,10 | 0,09 | 0,31 | 1,3 | 20,0% |
| new-nodo.q | 6 | 1,88 | 2,03 | 0,19 | 1,06 | 0,81 | 0,25 | 0,10 | 0,32 | 2,8 | 24,0% |
| new-nodo.q | 12 | 1,01 | 1,23 | 0,26 | 1,78 | 1,34 | 0,44 | 0,33 | 0,32 | 4,7 | 24,7% |

*Temps desglossat de cada fase en segons.*

![Temps de cada fase desglossades. L’etiqueta de cada barra és el temps total mesurat](img/f8.webp)

![Evolució del temps dedicat al còmput i a la comunicació](img/f9.webp)

Amb un sol procés ($P = 1$), pràcticament el 100% del temps s’inverteix en la fase de càlcul pur (`compute`), amb un pes absolut de 39,87 s a `nodo.q` i de 11,21 s a `new-nodo.q`. A mesura que augmentem el nombre de processos ($P$), el temps dedicat al còmput per procés es redueix de manera notable a causa de la divisió dels batches. No obstant això, creix el temps dedicat a la fase de comunicació (`comm`), a $P = 12$, la comunicació passa a ser un fort coll d’ampolla, arribant a consumir fins a 9,53 s al nodo.q, fet que penalitza greument l’eficiència global del sistema.

A la taula de desglossament de fases, s’observa que la comunicació de la primera capa (`comm_dw0`) s’emporta la immensa majoria del trànsit de xarxa a cada iteració, ja que és on es transmet el volum més gran de pesos i neurones entre processos.

Un altre tema a destacar es que a mesura que augmentem el nombre de processos, va apareixent poc a poc la franja de espera (`wait`). Aquest temps mort s’explica perquè no tots els processos finalitzen el càlcul del seu subconjunt de patrons exactament al mateix instant. Com que les operacions del `MPI_Allreduce()` exigeixen una sincronització estricta, els processos més ràpids es queden bloquejats esperant els més lents, la qual cosa afegeix un overhead addicional que penalitza l’eficiència global del sistema.

El últim gràfic mostra l’evolució del gra de la paral·lelització enfrontant el cost temporal del càlcul pur per batch amb el cost de la comunicació per a cada iteració. S’observa com, en augmentar el nombre de processos ($P$), el temps de càlcul per batch disminueix mentre que el de comunicació creix progressivament fins que ambdues corbes s’encreuen abans d’arribar a $P = 12$. En aquest punt crític, el cost de comunicació supera el de còmput (25,1 ms enfront de 19,0 ms a nodo.q, i 4,7 ms enfront de 2,7 ms a new-nodo.q), fet que trenca l’equilibri de gra gruixut i fa que l’execució passi a estar limitada per la comunicació, justificant per què el rendiment deixa d’escalar.

### Ús de Intel·ligència Artificial

Per tal de mantenir total transparència, estem obligats a documentar els àmbits pertinents on s’han fet servir models de llenguatge o altres eines d’intel·ligència artificial per a la realització d’aquest projecte:

- Per a la recerca d’opcions avançades de la llibreria MPI, així com les comandes mpicc i mpirun.

- Per a generar scripts que processin els arxius de sortida de SLURM, en format .out per a generar un conjunt de dades més fàcil de treballar.

- Per a crear scripts en Python que generin gràfics complementaris amb les dades de sortida de SLURM, incloent la evolució del temps de execució i les corbes d’acceleració i eficiència.

## Part 3. OpenACC

[Codi a la branca OpenACC](https://github.com/NIU1752648/altes-prestacions-feedforward/tree/OpenACC)

### Introducció

Aquesta tercera i última pràctica tanca el projecte d’optimització de l’entrenament de la xarxa neuronal FeedForward per al reconeixement de dígits manuscrits. En aquesta última entrega s’aborda l’acceleració del còmput mitjançant acceleradors de maquinari (GPU) fent servir el model de programació basat en directives OpenACC, adoptant un model de programació (Host CPU / Device GPU).

L’objectiu no rau només en paral·lelitzar les rutines de còmput  de l’entrenament, sinó especialment en gestionar de manera eficient les transferències de dades entre la CPU i la GPU per tal de minimitzar els colls d’ampolla.

### Gestió de Dades entre la CPU i la GPU

En aquest model de programació Host CPU / Device GPU, les transferències de memòria a través del bus PCIe representen una de les operacions més lentes i amb més cost computacional de tot el sistema. Llavors un dels objectius principal a complir en aquest tipus de model és minimitzar el tràfic de dades entre el Host i el Device. aleshores el que es fa es mantenir totes les estructures de la xarxa neuronal a la memòria VRAM de la GPU durant tot el còmput del training, reduint la transferència entre la CPU i la GPU.

La preparació i reserva de memòria de les dades es fa al principi de la execució. Això s’implementa amb la directiva:

**`#pragma acc enter data [...]`**

Dins d’aquesta directiva es distingeixen dues estratègies segons l’origen i l’ús de cada dada:
- Si volem reservar la memòria i a més copiar les dades originals fem servir **`copyin()`**, com el cas de la matriu de pesos (`out_weights`) o bé els vectors de biaix (`bias`), que s’inicialitzen en un primer moment a la CPU. A més de enviar els datasets en un sol bloc continu un sol cop cap a la GPU.
- Si només volem reservar espai per la memòria, fem servir **`create()`** , per exemple per als vectors de de deltes (`dz, dactv`) i gradients (`dw, dbias`), a més del error acumulat (`loss`), ja que aquests s’escriuen directament a la GPU abans de ser llegits.

Un cop les dades han estat transferides o reservades a la GPU, cal assegurar-se que totes les funcions d’entrenament a training.c utilitzin directament aquestes adreces de memòria VRAM. Això s’aconsegueix amb la clàusula **`present()`**, indicant al compilador que ja hi ha memòria assignada per a aquestes dades a la GPU.

Durant l’execució del bucle d’entrenament cal intercanviar puntualment petites quantitats d’informació entre la CPU i la GPU. Per fer-ho sense haver de recrear les regions de memòria, s’utilitza la directiva:

**`#pragma acc update [...]`**

Aquesta directiva permet realitzar transferències  puntuals a través del bus PCIe mantenint la memòria del Device intacta. Podem diferenciar dos tipus de update:

- Utilitzem **`update device`** quan la CPU calcula o modifica una dada a la RAM i la GPU la necessita per a les iteracions posteriors

- Per altra banda s’aplica **`update host`** quan la GPU finalitza un còmput i la CPU necessita llegir el resultat per a diverses tasques.

I per últim, així com la reserva inicial de memòria es fa amb **`enter data`**, en finalitzar l’execució de l’entrenament cal alliberar de forma neta les regions de dades no estructurades creades a la VRAM. Aquesta neteja s’executa amb la directiva:

**`#pragma acc exit data [...]`**

Distingint dues clàusules segons la naturalesa de cada estructura:

- Apliquem **`copyout()`** únicament sobre aquelles dades calculades per la GPU que la CPU necessita posteriorment, com la matriu de pesos (`out_weights`) o bé els vectors de biaix (`bias`)

- Per a totes les dades intermediàries que ja no són necessàries en finalitzar el procés utilitzem **`delete()`**, que destrueix directament la memòria a la VRAM sense fer cap còpia cap al Host, evitant transferir les dades innecessàriament pel bus PCIe.

### Estratègia de Paral·lelització

#### Versió 1

La Versió 1 de la paral·lelització amb OpenACC és la traducció directa i literal de l’algorisme seqüencial patró a patró. Manté exactament l’estructura original del codi C, paral·lelitzant els bucles interns de cada funció amb directives pragma acc parallel loop

##### `init_deltas()`

Posa a zero dw i dbias de totes les capes a l’inici de cada batch, perquè s’hi acumulin les variacions dels 50 patrons. Cada element és independent: un fil per element.

```c
void init_deltas() {
    for (int i = 0; i < num_layers - 1; i++) {
        int n = num_neurons[i], m = num_neurons[i + 1];
        float* dbias = lay[i].dbias;
        float* dw = lay[i].dw;

        #pragma acc parallel loop present(dbias[0:n])
        for (int j = 0; j < n; j++)
            dbias[j] = 0.0;

        #pragma acc parallel loop present(dw[0:n*m])
        for (int j = 0; j < m * n; j++)
            dw[j] = 0.0;
    }
}
```

Treballem mitjançant punters locals, d’aquesta manera s’evita haver de copiar l’estructura a la GPU. Ja que la posada a zero de cada element és completament independent entre si, s’aplica una regió paral·lela sobre el bucle. S’afegeix la clàusula `present(...)` per a forçar al compilador a utilitzar la memòria VRAM ja que va ser reservada al main, evitant qualsevol transferència des de la CPU.

##### `forward_prop()`

Aquesta funció s’encarrega de calcular la propagació cap endavant patró a patró. Com que cada capa depèn estrictament dels resultats de l’anterior, el bucle extern que recorre les capes es manté a la CPU, mentre que els càlculs interns es paral·lelitzen a la GPU.

```c
(...)
#pragma acc parallel loop gang \
            present(w[0:n*n_prev], actv_prev[0:n_prev], bias[0:n], z[0:n], actv[0:n])
        for (int j = 0; j < n; j++) {
            float s = bias[j];
            #pragma acc loop vector reduction(+:s)
            for (int k = 0; k < n_prev; k++)
                s += w[j * n_prev + k] * actv_prev[k];
            z[j] = s;
            if (!sortida)
                actv[j] = (s < 0) ? 0 : s;
            else
                actv[j] = 1 / (1 + exp(-s));
        }
(...)
```

El bucle extern sobre les neurones de la capa actual és completament independent, cada neurona j s’assigna a un gang de la GPU. Llavors, dins de cada neurona j, el producte escalar sobre les neurones de la capa anterior es distribueix entre els fils vector del gang utilitzant una reducció de suma `reduction(+:s)`.

##### `back_prop()`

La funció s’encarrega de calcular la propagació de l’error cap enrere patró a patró. Com que cada capa necessita els valors d’error que ha deixat la capa següent, el bucle recorre les capes en sentit invers s’executa de forma seqüencial a la CPU. Paral·lelitzem a la GPU els càcluls interns de cada capa.

```c
  (...)
  // 1. dz i dbias
  if (sortida) {
      #pragma acc parallel loop present(dz[0:n], actv[0:n], dbias[0:n], y[0:n])
      for (int j = 0; j < n; j++) {
          dz[j] = (actv[j] - y[j]) * actv[j] * (1 - actv[j]);
          dbias[j] += dz[j];
      }
  } else {
      #pragma acc parallel loop present(dz[0:n], z[0:n], dactv[0:n], dbias[0:n])
      for (int j = 0; j < n; j++) {
          dz[j] = (z[j] >= 0) ? dactv[j] : 0;
          dbias[j] += dz[j];
      }
  }

  // 2. Gradient dels pesos
  #pragma acc parallel loop collapse(2) \
      present(dw[0:n*n_prev], dz[0:n], actv_prev[0:n_prev])
  for (int j = 0; j < n; j++)
      for (int k = 0; k < n_prev; k++)
          dw[j * n_prev + k] += dz[j] * actv_prev[k];

  // 3. Error cap enrere
  if (i > 1) {
      #pragma acc parallel loop gang vector \
          present(dactv_prev[0:n_prev], w[0:n*n_prev], dz[0:n])
      for (int k = 0; k < n_prev; k++) {
          float s = 0;
          #pragma acc loop seq
          for (int j = 0; j < n; j++)
              s += w[j * n_prev + k] * dz[j];
          dactv_prev[k] = s;
      }
  }
```

Els càlculs es divideixen en tres kernels independents a la GPU per evitar condicions de carrera. Primerament, s’assigna un fil per cada neurona j i es calcula `dz` i es acumula directament al gradient del biaix `dbias`. En el segon kernel es fa el càlcul dels gradients de pesos `dw`, fent un `collapse()` del bucles j i k. Com que cada fil s’encarrega d’un pes exclusiu, no tenim condicions de carrera al escriure a `dw`. Finalment enviem l’error cap a la capa anterior `dact_prev`, per solucionar conflictes d’escriptura sobre el mateix element k, es giren els bucles, l’extern es recorre en paral·lel i l’intern seqüencialment. Així, cada fil calcula de forma aïllada el sumatori d’error per a una única neurona.

##### `update_weights()`

Aquesta funció s’encarrega, després de haver calculat els gradients corresponents a `dw` i `dbias`, d’ajustar les matrius de pesos i els vectors de biaix de cada capa en funció de la taxa d’aprenentatge `alpha`.

```c
void update_weights(void) {
    float a = alpha;
    for (int i = 0; i < num_layers - 1; i++) {
        int n = num_neurons[i], m = num_neurons[i + 1];
        float* w = lay[i].out_weights;
        float* dw = lay[i].dw;
        float* bias = lay[i].bias;
        float* dbias = lay[i].dbias;

        #pragma acc parallel loop collapse(2) present(w[0:n*m], dw[0:n*m])
        for (int j = 0; j < m; j++)
            for (int k = 0; k < n; k++)  // Update Weights
                w[j * n + k] = w[j * n + k] - (a * dw[j * n + k]);

        #pragma acc parallel loop present(bias[0:n], dbias[0:n])
        for (int j = 0; j < n; j++)  // Update Bias
            bias[j] = bias[j] - (a * dbias[j]);
    }
}
```

Per cada capa, es paral·lelitza la matriu de pesos sobre la capa actual i l’anterior mitjançant un `collapse(2)`. També es paral·lelitza el bucle sobre el nombre de neurones de la capa, on cada fil actualitza el biaix d’una neurona. S’especifica la clàusula `present(...)` ja que com que totes les dades estan a la GPU des de la inicialització, les operacions es realitzen integrament a la VRAM.

##### `feed_input()`

Aquesta funció llegia del dataset a la CPU la imatge del patró p i la copiava a la capa d’entrada, però com tot el conjunt de dades ara resideix a la GPU gracies al `enter data copyin(X)`, la funció compia el patró directament des de la VRAM cap a la capa d’entrada. La funció es paral·lelitza entre els fils de la GPU especificant `present(...)` ja que els càlculs es fan a la GPU directament i evitant tràfic entre la CPU i la GPU.

```c
void feed_input(const char* set, int i) {
    int n = num_neurons[0];
    float* actv = lay[0].actv;
    const char* img = set + (size_t)i * n;

    #pragma acc parallel loop present(actv[0:n], img[0:n])
    for (int j = 0; j < n; j++)
        actv[j] = img[j];
}
```

##### `compute_loss()`

La funció s’encarrega de calcular l’error de pèrdua del patró p mitjançant Binary Cross-Entropy sobre les neurones de la capa de sortida.

```c
void compute_loss(int i, float* loss) {
    int n = num_neurons[num_layers - 1];
    float* actv = lay[num_layers - 1].actv;
    const float* y = Y + (size_t)i * n;

    #pragma acc serial present(actv[0:n], y[0:n], loss[0:1])
    {
        double tmpcost = 0, p;
        for (int j = 0; j < n; j++) {
            p = actv[j];
            if (actv[j] < EPSILON) p = EPSILON;
            else if (actv[j] > 1 - EPSILON) p = 1 - EPSILON;

            tmpcost += y[j] * log(p) + (1 - y[j]) * log(1.0 - p);
        }
        // Arrodonim a float abans de sumar, com feia la versió original
        loss[0] += (float)(-tmpcost / n);
    }
}
```

Com que la capa de sortida conté únicament 10 neurones, paral·lelitzar un bucle tan petit no és eficient. Per això s’utilitza la directiva `serial`, que executa el càlcul dins d’un únic fil de la GPU.

#### Versió 2

##### Idea General

Amb la primera versió processem els patrons individualment, un a un. La idea de la segona versió és provar si podem processar tot el batch de cop. Això ens solucionaria un problema que observem amb el profiling: el programa executa uns 300.000 kernels, i això ralentitza molt el procés. De mitjana, el programa està més temps fent crides a la GPU que la GPU realment calculant. Per tant, la nostra idea és que si enviem menys llançaments de kernel, probablement tindrem un temps d’execució més ràpid, i en aquest cas la paral·lelització serà més eficient.

Això requereix que modifiquem les estructures de dades presents. En concret, hem de canviar els vectors `actv`, `z`, `dz` i `dactv` per matrius que incloguin tot el batch pel nombre de neurones d’aquella determinada capa. Això vol dir que les operacions matriu-vector que es fan al codi es converteixen en operacions matriu-matriu, les quals teòricament són molt més eficients a la GPU d’aquesta forma. El mostreig del dataset per epoch, és a dir, el vector `ranpat`, s’envia a cada epoch mitjançant un `update device`.

El primer problema que trobem amb aquest canvi és que el valor de `dw` ja no s’acumula patró a patró, sinó que es calcula tot de cop directament. Per tant, cada fil escriu a un índex diferent de la matriu de `dw`, i deixem de necessitar la funció `init_deltas()`. Com decidim treure la funció `init_deltas()`, hem de separar el càlcul del `dbias`. Trobem també que necessitem reestructurar la funció `compute_loss()`: com processem tot el batch de cop, hem de fer una reducció sobre el vector i hem de copiar al host un cop per epoch.

```c
// Forward per batch: un gang per (patró b, neurona j)
#pragma acc parallel loop collapse(2) gang \
    present(w[0:n*n_prev], actv_prev[0:B*n_prev], \
            bias[0:n], z[0:B*n], actv[0:B*n])
for (int b = 0; b < B; b++) {
    for (int j = 0; j < n; j++) {
        float s = bias[j];
        #pragma acc loop vector reduction(+:s)
        for (int k = 0; k < n_prev; k++)
            s += w[j * n_prev + k] * actv_prev[b * n_prev + k];
        z[b * n + j] = s;
        actv[b * n + j] = (sortida) ? 1 / (1 + exp(-s))
                                    : ((s < 0) ? 0 : s);
    }
}
```

##### Optimització de fils per gang

La següent optimització es fa amb opcions de compilació, i en concret amb com assignem la càrrega de treball entre gangs i vectors. Busquem un valor òptim per al nombre de gangs i per al nombre de fils per gang. Trobem que la millor configuració es troba amb els valors per defecte, excepte 64 fils per gang en `forward_prop`. En el cas del nostre programa, el gang processa un patró i una neurona, i fa el producte escalar dels vectors sobre l’índex $k$. Trobem que la reducció sobre aquest vector és òptima amb aquest valor.

```c
#pragma acc parallel loop collapse(2) gang vector_length(64) \
    present(...)
for (int b = 0; b < B; b++)
    for (int j = 0; j < n; j++) {
        float s = bias[j];
        #pragma acc loop vector reduction(+:s)
        for (int k = 0; k < n_prev; k++)
            s += w[j * n_prev + k] * actv_prev[b * n_prev + k];
        ...
    }
```

##### Cua asíncrona

La darrera optimització es deu a una observació en el profiling que es fa amb el treballat fins ara. El profiling mostra que el procés feia 20.000 crides a la sincronització amb el device. En molts casos això ho podíem reduir, perquè la CPU no necessitava les dades de la GPU. És a dir, la majoria d’aquests kernels eren dins d’un epoch, i la CPU principalment només esperava dades al final d’un epoch. Per tant, decidim posar una cua asíncrona per treure totes aquestes sincronitzacions implícites innecessàries. Llavors la CPU només espera la GPU quan realment necessita les seves dades. Amb aquest canvi esperem que es llenci el mateix nombre de kernels, però que el temps igualment es redueixi, ja que la CPU no estarà esperant tant de temps.

```c
#pragma acc update device(ranpat[0:np]) async(1)
// ... (kernels del batch) async(1) ...
#pragma acc update host(loss[0:1]) async(1)
#pragma acc wait(1)   // la CPU només espera quan necessita la dada
```

### Compilació i execució

La compilació del programa es realitza mitjançant el compilador **`nvc`** de l’NVIDIA HPC SDK utilitzant les opcions `-Ofast` i `-gpu=fastmath` per a l’optimització escalar a la CPU i GPU respectivament, `-acc=gpu` per generar el codi natiu d’acceleració OpenACC per a la GPU. S’inclouen els flags `-DFWD_VL=64` per variar threads per gang en el forward prop (vegeu «Optimització de fils per gang») i `-DUSE_ASYNC` per activar la cua asíncrona (vegeu «Cua asíncrona»). S’inclou essencialment la flag `-Minfo=accel`, la qual permet obtenir el diagnòstic del compilador en temps de compilació per confirmar quins bucles s’han paral·lelitzat i comprovar que no es generin còpies de memòria implícites entre el Host i el Device.

Per a l’anàlisi de rendiment, incloem la possibilitat de d’activar el profiling amb l’eina **`nsys profile --stats=true`**, la qual desglossa els temps d’execució dels kernels i el volum de transferències pel bus PCIe

Vegeu `acc.sub`:

```sh
#!/bin/bash
#SBATCH -N 1 # number of nodes
## #SBATCH --exclusive
#SBATCH -w aolin-gpu-1
#SBATCH --partition=cuda-ext.q
## Reserva la 5070
#SBATCH --gres=gpu:GeForceRTX5070:1

module load nvhpc

SRC="main.c common/common.c configuration/config.c layer/layer.c randomizer/randomizer.c initialize/initialize.c training/training.c"

# -Minfo=accel: mostra quins bucles s'han paral·lelitzat i quines còpies es generen
nvc -Ofast -gpu=fastmath -DFWD_VL=64 -DUSE_ASYNC -acc=gpu -Minfo=accel $SRC -o exec_acc -lm

nvidia-smi --query-gpu=name --format=csv,noheader
./exec_acc configuration/configfile.txt

## Profiling: temps de kernels vs transferències (descomenteu per analitzar)
## nsys profile --stats=true -o perfil_acc ./exec_acc configuration/configfile.txt
## Llistat de kernels i transferències en temps d'execució:
## NVCOMPILER_ACC_NOTIFY=3 ./exec_acc configuration/configfile.txt
rm ./exec_acc
```

### Anàlisi de rendiment

En aquest apartat es presenta l’anàlisi d’eficiència i millora de la paral·lelització amb OpenACC. L’objectiu principal és quantificar el guany en temps d’execució (speedup) i validar que les paral·lelitzacions en GPU conserven la precisió del model. Hem avaluat el rendiment sobre dues targetes gràfiques d’arquitectures diferents (NVIDIA GeForce RTX 5070 i RTX 3080).

A la taula comparativa es resumeix l’evolució del rendiment temporal, l’acceleració (speedup), la quantitat de llançaments de kernels i la precisió del model a mesura que s’apliquen les diferents fases d’optimització en OpenACC.

| Versió | Temps RTX 5070 (s) | Temps RTX 3080 (s) | Speedup | Llançaments de kernels | Encerts (/946) |
|:--|:-:|:-:|:-:|:-:|:-:|
| Seqüencial (CPU node) | 4,904831 | — | 1,0 | 0 | 928 |
| V1 (patró a patró) | 3,24375 | 3,056608 | 1,51 | 333.810 | 929 |
| V2 (batch, matrius base) | 0,191677 | 0,207374 | 25,59 | 11.025 | 929 |
| V2 + `vector_length(64)` | 0,173764 | 0,178266 | 28,23 | 11.025 | 930 |
| V2 + vl64 + cua asíncrona | 0,118314 | 0,139333 | 41,46 | 11.025 | 930 |

*Comparativa de temps d’execució, speedup respecte a la versió seqüencial, nombre de llançaments de kernels i encerts del test per a les diferents versions d’OpenACC.*

![Temps per versió i GPU](img/f10.webp)

A nivell de precisió, la taxa d’encerts es manté totalment estable entre 928 i 930 sobre 946 patrons de test en totes les versions, la qual cosa confirma que la paral·lelització en GPU preserva intacte el comportament del model. Pel que fa al rendiment, la Versió 1 pateix un fort coll d’ampolla a causa dels 333.810 llançaments de kernels molt petits, el que es tradueix en un speedup molt modest de 1,51x (3,24 s).

El gran salt d’eficiència s’assoleix amb la Versió 2, on el processament per matrius i batchs de 50 patrons redueix els llançaments a 11.025 i puja l’acceleració directament fins als 25,59x (0,191 s). Posteriorment, l’ajust de vector_length(64) millora el còmput en les capes petites arribant a 28,23x (0,173 s), i la introducció de les cues asíncrones (async) permet a la CPU encuar tasques sense bloquejar-se, aconseguint el temps de 0,118 s (speedup de 41,46x). En aquesta versió final optimitzada, la targeta RTX 5070 s’imposa clarament a la RTX 3080 (0,118 s enfront de 0,139 s) gràcies a la seva major capacitat de còmput paral·lel quan la GPU treballa a ple rendiment.

Per tal d’analitzar la distribució del còmput a l’accelerador, aquesta figura mostra el percentatge de temps absorbit per cada kernel durant l’execució a la GPU.

![Temps d’execució dels kernels per versió i GPU](img/f11.webp)

La figura mostra l’evolució del temps total de kernels a la GPU mesurat amb nsys per a les dues targetes gràfiques (RTX 5070 i RTX 3080) al llarg de les tres versions, on cal notar que l’escala horitzontal es redueix a cada panell per adaptar-se a la gran millora de temps.

A la Versió 1 (per patró), el temps acumulat de kernels és de 899 ms a la RTX 5070 i 1.177 ms a la RTX 3080, El kernel `loss` representa el coll d’ampolla principal (superant els 350 ms a la 5070) pel fet d’executar-se serialment a cada patró.

A la Versió 2 (per batch), el còmput total de kernels cau dràsticament fins als 103 ms (5070) i 118 ms (3080). En paral·lelitzar el batch, el kernel loss es redueix des dels 350 ms a només 7,5 ms, i el kernel del forward passa a ser el més costós (~53 ms), seguit del gradient de pesos (gradient dw, ~18 ms).

A la V2 optimitzada (+ vl64 + async), s’assoleix el temps mínim de kernels de 86 ms (5070) i 101 ms (3080). L’aplicació de vector_length(64) redueix el kernel forward de 53 ms a 36 ms, i la introducció de la cua asíncrona aporta la millora més gran: redueix les sincronitzacions de 22.103 a només 36, eliminant els bloquejos de la CPU i mantenint la GPU treballant de forma continuada.

En conclusió, l’acceleració obtinguda d’uns 41x a la RTX 5070 (passant de 4,90 s a 0,118 s) demostra l’èxit de l’entrenament en GPU conservant intacta la precisió del model. L’objectiu de minimitzar les transferències per PCIe és indispensable però no suficient: la vertadera clau del rendiment rau en el nivell de detall de còmput, on la reestructuració per batch i l’ús de la cua asíncrona eliminen el sobrecost de llançament de kernels i permeten aprofitar al màxim el paral·lelisme del maquinari.

### Ús d’Intel·ligència Artificial

Per tal de mantenir total transparència, es documenten els àmbits on s’han fet servir models de llenguatge o altres eines d’intel·ligència artificial en aquesta secció:

- Per a la recerca d’opcions de directives OpenACC i de flags de nvc, com async, vector_length i -gpu=fastmath.
- Per a generar scripts que processin els arxius de sortida de SLURM i de nsys, en format .out, per obtenir medianes i totals per kernel.
- Per a crear scripts en Python que generin els gràfics complementaris.
