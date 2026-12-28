# Etiquetatge de roba

*Sergi Palau Travé, Oriol Figueras Ollé, Nicolás Merayo Martos i Miguel Arlindo Correia Salgueiro. Intel·ligència Artificial, UAB, maig de 2026.*

## Introducció a la pràctica

Aquest treball se centra en el desenvolupament d’un sistema d’*etiquetatge automàtic* d’imatges de roba. L’objectiu és crear un etiquetadora capaç de reconèixer automàticament tant el *color* com el *tipus de peça de roba* d’una imatge, amb la finalitat de permetre *cerques intel·ligents* dins d’una botiga online.

La idea principal consisteix a implementar un *cercador* que permeti als usuaris buscar peces de roba segons el color, el tipus de peça o la combinació d’ambdues característiques. En lloc d’etiquetar manualment totes les imatges, el sistema realitza aquest procés de manera automàtica mitjançant tècniques d’*aprenentatge automàtic*, generant dues etiquetes principals: una *etiqueta de color* i una *etiqueta de forma*.

El projecte es divideix en tres grans blocs diferenciats:

- *Etiquetatge automàtic del color*.

- *Etiquetatge automàtic de la forma*.

- *Implementació d’un cercador intel·ligent d’imatges*.

El primer bloc correspon a l’*etiquetatge automàtic del color* mitjançant *aprenentatge no supervisat*. Aquesta part consisteix a detectar els *colors predominants* d’una imatge sense disposar d’etiquetes prèvies. Per fer-ho, cada píxel es representa dins de l’*espai de color RGB*, on cada component correspon a una dimensió diferent.

L’algorisme utilitzat és el **KMeans**, un mètode d’*agrupament* que organitza píxels similars en diferents *clústers*. Cada *clúster* representa un color predominant de la imatge. Un dels principals reptes d’aquest algorisme és determinar el valor òptim de `K`, és a dir, el nombre de grups de colors. Per solucionar-ho, s’utilitza la mesura *Within Class Distance* (*WCD*), que avalua la *compactació* dels *clústers* i permet seleccionar un valor de `K` adequat. Finalment, els colors predominants detectats es transformen en etiquetes textuals.

El segon bloc del projecte correspon a l’*etiquetatge automàtic de la forma* de les peces de roba. En aquest cas es tracta d’un problema d’*aprenentatge supervisat*, ja que el model aprèn a partir d’imatges prèviament etiquetades.

Per representar la forma de les peces, les imatges es transformen primer a *escala de grisos* per reduir la informació relacionada amb el color i centrar l’anàlisi en les formes i textures. Posteriorment, cada imatge es converteix en un *vector de característiques* de dimensió $4800$, corresponent a una imatge de mida $80 \times 60$ píxels.

Per a aquesta tasca s’utilitza l’algorisme **KNN** (*K-Nearest Neighbors*), que classifica una imatge nova comparant-la amb les imatges d’*entrenament* i assignant-li la *classe majoritària* entre els seus *veïns més propers* dins de l’*espai de característiques*.

Finalment, l’últim bloc del projecte consisteix en la implementació d’un *cercador d’imatges*. Una vegada obtingudes les etiquetes de color i forma, es construeix un sistema capaç de recuperar imatges segons les característiques indicades per l’usuari.

El sistema desenvolupat permet:

- *Cerca per color*.

- *Cerca per forma*.

- *Cerca combinada* entre color i forma.

- *Anàlisi de precisió* dels classificadors.

- Gràfiques comparatives de **KMeans** on es compara `k` vs. *Coeficient de Fisher*, `k` vs. *iteracions* i `k` vs. *Temps*.

- *Visualització de segmentacions* del **KMeans**.

- *Matriu de confusió* per forma (**KNN**) (matriu on es veu quines formes es confonen entre elles).

- Gràfic **t-SNE** dels colors predits (mapa de punts on es veu la *distribució de l’espai de característiques* tant en els valors reals com en els predits).

## Mètodes d’anàlisi implementats

### Anàlisi Qualitatiu

L’objectiu de l’*anàlisi qualitatiu* és avaluar visualment la *precisió* i comportament dels algorismes en la cerca de color i de forma. La qualitat de les etiquetes assignades pels nostres algorismes. A diferència de les *mètriques numèriques*, aquesta anàlisi permet observar directament com els paràmetres escollits influeixen en els resultats reals de cerca.

És fonamental per l’estudi perquè, una precisió alta sobre paper no sempre es tradueix a un bon funcionament pràctic. Per exemple, el sistema podria presentar un *percentatge d’error* baix, però si en una situació real l’usuari cerca una samarreta vermella i l’algorisme retorna una negra, malgrat que les estadístiques el nostre objectiu no es compliria.

A més, aquesta anàlisi visual actua com una eina de *depuració* (*debugging*) fonamental. Ens permet observar el comportament intern dels algorismes i detectar mancances específiques. Identificar visualment on falla la *segmentació del color* o la *classificació de la forma* ens ajuda a encaminar el *disseny experimental* i a construir millores més robustes per al nostre sistema.

#### Cerca per Color

L’objectiu d’aquest mòdul és permetre a l’usuari filtrar el conjunt de dades en funció de les *etiquetes de color* obtingudes mitjançant l’algorisme **KMeans**. Atès que una sola peça de roba pot ser multicolor, el sistema no es limita a buscar un únic *color dominant*, sinó que és capaç de processar consultes que involucren diversos colors simultàniament. En aquest cas, vam decidir que seria beneficiós implementar diversos *modes de cerca*:

- *Mode AND*: on retornem només les imatges que contenen tots els colors especificats en la cerca.

- *Mode OR*: que retorna les imatges que contenen, almenys, un dels colors de la consulta.

Per exemple, si cerquem `[Red Blue]`:

> `Mode: AND`  
> `Found: 10 images`

> `Mode: OR`  
> `Found: 306 images`

Això ens ha ajudat a comprendre millor com funcionen aquest tipus de cerca i dona més llibertat al client a decidir quina cerca és la més idònia per a les seves circumstàncies.

Per altra banda, per facilitar l’*anàlisi qualitativa*, vam afegir un peu de pàgina en cada de les imatges cercades on es comparen les *etiquetes predites* pel nostre model amb les del *Ground Truth*, és a dir, les etiquetes reals assignades prèviament (el nostre objectiu).

Per exemple:

> `P: Red Blue Purple Black`  
> `R: Blue Purple`

Aquest peu de pàgina es complementa perfectament amb la implementació d’unes vores de colors que representant l’encert de la predicció. Aquestes vores els hem implementat a partir d’un sistema de colors a l’estil dels semàfors:

- *Verd*: ha de tenir una *coincidència exacta* entre la nostra predicció i la del *Ground Truth*.

- *Groc*: una *coincidència parcial* (per exemple, hem predit correctament almenys un color o el **KMeans** ha detectat un color extra no present al *GT*).

- *Vermell*: *coincidència nul·la*; etiquetes completament incorrectes.

![Cerca per Color](img/k1.webp)

Aquestes addicions a la interfície de cerca no són només estètiques, sinó que resulten fonamentals per diagnosticar el comportament del model en escenaris complexos. L’ús combinat de les *vores de colors* i la comparació directa amb el *Ground Truth* ens permet identificar *patrons d’error* recurrents que les mètriques globals podrien ometre.

Per exemple, hem pogut observar com factors externs com ara la presència de tons de pell similars a colors de la roba, ombres pronunciades o fons amb textures variades interfereixen en la segmentació del **KMeans** i generen etiquetes addicionals.

#### Cerca per Forma

En aquesta opció busquem cercar les nostres imatges en funció de la *forma* de la peça de roba corresponent. A diferència del color, la forma és un *atribut únic* en el nostre conjunt de dades: una imatge només pot tenir una *etiqueta de classe* (per exemple, “Jeans” o “Socks”).

La *visualització de la cerca per forma* segueix una estructura similar a l’anterior per mantenir la consistència de la interfície. L’usuari selecciona una categoria de roba i el sistema recupera totes les imatges que el **KNN** ha classificat dins d’aquella etiqueta.

Donat que no existeix la *coincidència parcial* en la tipologia de la peça, el *sistema de semàfors* se simplifica a dos estats: *verd* per a la coincidència exacta i *vermell* quan l’algorisme classifica erròniament la peça. A més, cada imatge inclou el text descriptiu on es mostra clarament la *classe Predita* (P) i la *classe Real* (R).

![Cerca per Forma](img/k2.webp)

#### Cerca Combinada

La *cerca combinada* representa un nivell alt d’interacció amb el sistema, ja que permet a l’usuari realitzar consultes complexes que integren atributs de forma i color simultàniament (per exemple, “Red Jeans”). Aquesta funcionalitat posa a prova la *precisió conjunta* dels algorismes **KNN** i **KMeans**, avaluant si el sistema és capaç de retornar resultats que siguin coherents en ambdues dimensions.

En aquest mòdul, la *jerarquia visual* de les vores s’adapta per reflectir la complexitat de la consulta:

- *Verd*: s’assigna quan la imatge recuperada coincideix totalment en sentit de forma i de colors.

- *Groc*: aquest estat indica que l’algorisme ha encertat la forma de la peça, però el color només és parcialment correcte. Hem prioritzat la *forma* en aquest criteri, ja que un error en la tipologia de la peça sol considerar-se un error més greu que una imprecisió en el matís del color.

- *Vermell*: *coincidència nul·la*; etiquetes de color i forma completament incorrectes.

Aquesta eina és la que ens ha permès extreure les *conclusions* més rellevants sobre el comportament global de l’etiquetadora. Ens ha permès validar de manera empírica la *sinergia* entre els dos algorismes principals del projecte. L’experiència de navegar pels resultats ens ha demostrat que el sistema és especialment *robust* en categories amb siluetes ben definides i colors saturats. No obstant això, també ens ha permès identificar que els *errors de classificació* solen ser més freqüents en peces amb *textures complexes* o colors neutres, on el *soroll visual* dificulta una *predicció exacta*.

![Cerca Combinada](img/k3.webp)

#### Visualització de Segmentació Kmeans

Mentre que les *eines de cerca* ens permeten avaluar el funcionament global de l’etiquetadora, si volem detectar *rareses* en imatges específiques podem utilitzar la *visualització de la segmentació* de l’algorisme **KMeans**. Fent ús de la funció `visualize_kmeans`, podem analitzar com el model agrupa els píxels d’una imatge individual.

![Visualització Kmeans](img/k4.webp)

La *visualització* genera una figura composta per tres gràfics fonamentals:

- *Imatge Original*: mostra la imatge sense processar, que funciona com a referència visual dels colors reals de la peça.

- *Imatge Segmentada* (**KMeans**): construeix una versió de la imatge on cada píxel és substituït pel color exacte del seu *centroide* assignat.

- *Núvol de Punts 3D*: representa tots els píxels de la imatge com a punts dins de l’*espai tridimensional RGB*.

Aquesta manera de visualitzar les fotos individualment és imprescindible durant el desenvolupament per ajustar diferents paràmetres de l’algorisme. Amb el *núvol de punts 3D* és possible observar si s’estan creant *clústers redundants*. A més, la *imatge filtrada* ens ajuda a entendre com els colors del fons, la pell dels models o bé els reflexos i les ombres acaben generant *centroides* no desitjats.

#### Visualització de l’Espai de Característiques KNN

Per una banda, les cerques visuals ens mostren el resultat final dels algorismes, però és igualment important entendre com el model **KNN** percep i organitza la informació. Atès que l’*espai de característiques* amb el que treballa el **KNN** sol tenir una *alta dimensionalitat*, és impossible visualitzar-lo directament. Per solucionar aquest inconvenient, hem utilitzat de forma auxiliar l’algorisme **t-SNE** (*t-Distributed Stochastic Neighbor Embedding*) per poder projectar les dades en un *pla bidimensional*.

Aquesta eina genera un *gràfic comparatiu* amb dos panells que mostren la *distribució* de les imatges del *test* sobreposades al *conjunt d’entrenament*. A l’esquerra, es mostren les imatges agrupades segons la seva *etiqueta real*, per a poder observar l’extracció de les etiquetes de forma. I a la dreta, es mostren els mateixos punts, però ara acolorits segons la *predicció* del nostre model. Si el mètode és bo, s’han de poder visualitzar les diferents classes, ja que haurien de formar *clústers* prou separats i ben distribuïts. Si no, els punts es generen de forma bruta formant un *núvol caòtic*.

![Ordenació KNN segons espai de característiques](img/k5.webp)

La *comparació visual* ens permet observar directament com l’elecció de l’*espai de característiques* afecta l’ordenació i distribució de les imatges. Ens ha servit per contrastar els diferents mètodes de generació implementats: com el mètode base `Flatten` i les alternatives com `Gray`, `ColorProb`, `Mean` o `Variance`. En comparar cada mètode, resulta evident per què algunes tècniques afavoreixen l’*ordenació lògica* de les imatges, mentre que altres generen una *projecció* desastrosa.

### Anàlisi Quantitatiu

L’objectiu de l’*anàlisi quantitatiu* és avaluar numèricament la *precisió* i comportament dels algorismes en la cerca de color i de forma. Aquest tipus d’anàlisi requereix eines de *suport visual* per extreure’n conclusions significatives i per distingir les dades rellevants de les no rellevants.

#### Mesura de la precisió dels classificadors

La base de l’*anàlisi quantitativa* d’aquest projecte és l’avaluació de la *precisió* dels models. A continuació, es mostren les funcions que s’han usat per avaluar els dos mètodes de *classificació*.

- Avaluació de la precisió de la forma: `get_shape_accuracy` Degut a que el classificador **KNN** per la forma només prediu una sola etiqueta, l’avaluació de la *precisió* d’aquest algorisme és senzilla: es calcula amb el nombre mitjà d’encerts d’un conjunt d’imatges, expressat en percentatge. A continuació es mostra el pseudocodi:

          P = convertir totes les etiquetes_prediccio a minúscules
          C = convertir totes les etiquetes_certes a minúscules
          coincidencies = comptar quantes vegades P[i] és igual a C[i]
          total = longitud de la llista P
          resultat = (coincidencies / total) * 100
          retornar resultat

- Avaluació de la precisió del color: `get_color_accuracy` Com el classificador **KMeans** sí que pot retornar més d’una etiqueta, usar el mateix mètode d’avaluació seria erroni, ja que no s’estaria penalitzant el fet de detectar colors que no hi són o no són principals en la imatge. Per aquest motiu el mètode d’avaluació del **KMeans** ha sigut el *Jaccard Index*, una *mètrica de similitud* de conjunts que es calcula de la següent manera: $$J(Predits, Reals) = \frac{|Predits \cap Reals|}{|Predits \cup Reals|}$$ La funció d’avaluació té la següent estructura:

          total_score = 0
          n = longitud(etiquetes_kmeans)
          Per a cada imatge i des de 0 fins a n-1:
              S_pred = conjunt de colors predits per la imatge i
              S_real = conjunt de colors reals per la imatge i
              interseccio = mida del conjunt (S_pred INTERSECCIÓ S_real)
              unio = mida del conjunt (S_pred UNIÓ S_real)
              si unio > 0:
                  total_score = total_score + (interseccio / unio)
          resultat_final = (total_score / n) * 100
          retornar resultat_final

#### Estadístiques del KMeans

Un dels mètodes d’anàlisi fonamentals ha estat la funció `Kmeans_statistics`, la qual permet avaluar l’evolució del rendiment d’una instància de **K-Means** per a un rang determinat de *clústers* ($k$).

La funció visualitza l’evolució de tres paràmetres crítics:

1.  Valor de l’heurística.

2.  Nombre d’iteracions fins a la convergència.

3.  Temps d’execució.

Aquesta anàlisi ens ha permès obtenir una *intuïció general* sobre quins valors de $k$ són més adequats per a una imatge concreta. Com s’observa a la figura següent, per a aquest cas específic, un valor de $k = 4$ sembla el més idoni, ja que s’hi identifica un clar *punt de colze* (“elbow point”) on la millora de l’*heurística* se suavitza.

![Estadístiques d’una instància de K-Means en 2D.](img/k6.webp)

Tanmateix, aquesta aproximació individual no és suficient per realitzar prediccions en conjunts de dades massius, ja que el valor de $k$ òptim pot variar significativament entre imatges. Per resoldre-ho, s’ha determinat un *rang de k* globalment útil mitjançant la visualització en 3D d’aquesta funció.

El gràfic 3D executa la funció sobre un conjunt d’imatges representatiu i genera les mateixes *mètriques* en tres dimensions. Aquesta visió de conjunt permet acotar, tant inferiorment com superiorment, els valors de $k$ que hauran d’explorar altres algorismes d’optimització en etapes posteriors.

![Estadístiques agregades del conjunt de K-Means en 3D.](img/k7.webp)

En aquest gràfic es pot observar com la *distribució de punts* es manté relativament compacta per a valors de $k \in [2, 6]$, mentre que a partir de $k = 8$ s’aprecia una clara *dispersió de resultats* i un augment de la *inestabilitat*. D’aquí es conclou que limitar el nombre de *clústers* màxim a $k = 6$ resulta una estratègia encertada des del punt de vista de l’*eficiència computacional* sense sacrificar qualitat.

#### Estadístiques avançades del KMeans

S’ha implementat un mètode d’avaluació de paràmetres enfocat a optimitzar el classificador de color. Aquesta etapa de *fine-tuning* ha permès determinar quines configuracions maximitzen la *precisió* (*accuracy*) del model i quines opcions resulten més consistents.

S’han estudiat quatre paràmetres clau:

1.  **Heurística (`heuristic`):** L’*heurística* utilitzada és un paràmetre fonamental del classificador. Mitjançant l’*interfície gràfica*, s’ha analitzat com varia la *precisió* del model en funció de la *mètrica* escollida, mantenint la resta de variables constants.

    ![Gràfic de precisió (Accuracy %) vs. Heurística del model K-Means.](img/k8.webp)

    S’observa que no hi ha canvis dràstics en la *precisió* segons l’*heurística*. No obstant això, la *distància intra-classe* (*Within-Cluster Distance*, $WCD$) i el *coeficient de Fisher* ($FC$) ofereixen resultats superiors, amb un rendiment lleugerament més elevat per a la primera.

2.  **Inicialització (`initialization`):** L’algorisme **K-Means** és sensible a la selecció inicial dels *centroides*, fet que afecta tant la *precisió* final com la *velocitat de convergència*. Seguint la metodologia anterior, es compara la variació de la *precisió* segons el mètode d’inicialització aplicat.

    ![Gràfic de precisió (Accuracy %) vs. Mètode d’inicialització.](img/k9.webp)

    En aquest cas, l’impacte en la *precisió* és mínim entre els diferents mètodes d’*inicialització* testejats, mostrant una gran *robustesa* del model davant aquest paràmetre.

3.  **Màxim de clústers (`max_k`):** De manera anàloga a l’anàlisi de la secció anterior, s’ha avaluat el rendiment mitjà de la funció `find_bestK`. L’objectiu és determinar si limitar el nombre màxim de clústers a explorar millora la *precisió* global.

    ![Gràfic de precisió (Accuracy %) vs. Valor màxim de k.](img/k10.webp)

    Com es mostra a la figura superior, limitar el valor de `max_k` a $k=1$ o $k=2$ resulta perjudicial per al rendiment. Tanmateix, s’observa que augmentar el límit per sobre de $k=5$ no aporta cap millora significativa en la *precisió*.

4.  **Percentatge d’estabilització (`stabilization_percentage`):** Aquest paràmetre de la funció `find_bestK` (detallada a l’apartat «Funció Find BestK millorada») defineix el *llindar de canvi* en l’*heurística* entre valors de $k$ consecutius per determinar l’estabilització dels clústers.

    ![Gràfic de precisió (Accuracy %) vs. Percentatge d’estabilització.](img/k11.webp)

    Les proves indiquen que aquest paràmetre no suposa un factor clau ni determinant en la precisió final de l’algorisme.

El següent pas natural, després d’analitzar cada paràmetre de forma aïllada, és estudiar com interactuen entre ells. Per aquest motiu, s’ha desenvolupat una visualització mitjançant un *mapa de calor* que compara la *precisió* combinada de dos paràmetres simultàniament.

A continuació, es presenta el *mapa de calor* per als paràmetres $\texttt{stabilization\_percentage}$ i $\texttt{max\_k}$. En aquest s’observa que és possible assolir una *precisió* superior a les vistes anteriorment si s’escull una combinació òptima, com ara $\texttt{max\_k} = 6$ i $\texttt{stabilization\_percentage} = 16\%$.

![Mapa de calor: Percentatge d’estabilització vs. Max K vs. Precisió.](img/k12.webp)

#### Matriu de Confusió del KNN

Amb una *Matriu de Confusió* podem analitzar amb precisió com s’han etiquetat les mostres de *test* en comparació amb la seva realitat, a partir del *Ground Truth*. Mitjançant la funció `plot_knn_heatmap` hem pogut generar un *mapa de calor* que enfronta les prediccions del **KNN** amb les etiquetes reals.

![Matriu de Confusió KNN](img/k13.webp)

Els valors situats a la diagonal de la *matriu de confusió* representen els encerts, la coincidència exacta entre la predicció i la realitat. Com més altes siguin les xifres en la diagonal, més robust és el resultat obtingut del nostre model. En canvi, els valors fora de la diagonal indiquen quines classes estan “interferint” amb les altres. Això ens permet quantificar la debilitat del model davant de categories visualment similars.

Per exemple, s’ha pogut observar que el model té una mancança en confondre les imatges que representen les categories de calçat, com les xancletes, sabates de taló i sandàlies. Aquest fet és completament lògic, ja que les seves siluetes i proporcions són molt similars, dificultant que el **KNN** trobi *fronteres de decisió* nítides. Gràcies a aquest *mapa de calor*, podem concloure que el sistema no falla de manera aleatòria, sinó que els errors estan concentrats en famílies de peces de roba.

## Millores sobre Kmeans i KNN

A continuació tractarem les millores implementades a l’algorisme amb la finalitat de millorar tant la precisió en les prediccions com el temps d’execució.

### Millores en l’algorisme KMeans

L’algorisme **Kmeans** és significativament més imprecís que el **KNN**. Resultat que és d’esperar pel simple fet que l’*espectre de color* visible és més gran que la mostra de *labels* possibles que presenta el nostre *dataset*, per tant, podem dir que hi ha més lloc per a confusió en quant es tracta a color.  
El millor resultat obtingut amb el **Kmeans** original ha estat amb la següent configuració:

|                |            |                     |          |
|:--------------:|:----------:|:-------------------:|:--------:|
| Inicialització | Heurística | $\%$ Estabilització | K Màxima |
|    "First"     |    WCD     |       $19\%$        |   $5$    |

aquest ha obtingut una *precisió* del 37.892%. Els resultats previs s’han obtingut per generació de gràfics d’exploració de paràmetres amb la interfície que hem implementat. (Vegeu apartat 4)  
Presentem 5 millores per a l’algorisme original.

#### Inicializations de Kmeans

El primer paràmetre que es proposa alterar és la forma de crear els *centroides* quan inicialitzem l’algorisme. Tenim quatre formes de fer-ho: **First**, **Random**, **Custom** i **K++**.

L’opció **First** pren els $k$ primers punts de $X$ diferents entre si, això es fa ràpidament amb la funció `np.unique()`. **Random** agafa $k$ punts aleatoris de $X$. **Custom** genera $k$ punts equidistants distribuïts sobre la diagonal de $X$. **K++** té un funcionament més complicat:

A continuació mostrem resultats obtinguts d’alterar la *k* màxima amb el perfil d’*inicialització*:

![Comparativa mètodes d’inicialització vs K Màxima)](img/k14.webp)

En aquesta mostra petita de models observem com l’algorisme d’inicialització **K++** fa alguna millora en la *precisió* i obté el millor resultat en aquest cas. Però, tot i ser millor, la diferència no és significativa. Analitzem la diferència en el *cost computacional* de les diferents opcions:

![First](img/k15.webp)

![Random](img/k16.webp)

![Custom](img/k17.webp)

![K++](img/k18.webp)

*Temps de execució per al algorisme Kmeans amb un rang de k per a les diferentes options d’inicialització.*

Vegem que en el cas rellevant de l’algorisme **K++**, el temps d’execució sembla tenir una forma exponencial i gairebé més que duplica el temps per a valors de *k* alts. Tot i que això no és rellevant, ja que podem assumir que, com a molt, hi haurà 3 colors diferents en una imatge. Per tant, només té sentit observar les diferències en els paràmetres en un entorn de $k$ màxima igual a 3.

#### Funció Find BestK millorada

La funció `find_bestK` determina el nombre òptim de clústers ($K$) analitzant l’evolució d’una *heurística* a mesura que $K$ augmenta. L’objectiu és trobar el *punt de colze* o d’estabilització on afegir més clústers no aporta una millora significativa. L’algorisme itera des de $K=1$ fins a un valor màxim especificat ($K_{max}$). Per a cada valor de $K$, s’executa una instància de **KMeans** amb la mateixa configuració que la classe actual i s’avalua l’heurística adient ($WCD, BCD, FC$): La funció es basa en el *canvi relatiu percentual* entre iteracions consecutives. Definim el valor de l’heurística per a un nombre $k$ de clústers com $V_k$. El percentatge de canvi ($\Delta V_k$) es calcula com:

$$\Delta V_k = 100 \cdot \frac{V_k - V_{k-1}}{|V_{k-1}|}$$

L’algorisme s’atura i selecciona $K_{opt} = k-1$ quan es compleix la *condició d’estabilització* definida pel paràmetre `stabilization_percentage`, que té com a valor predeterminat 20%:

1.  Si l’objectiu és **minimitzar** l’heurística (cas *WCD*): Considerem que l’estabilitat es compleix quan el valor absolut del canvi és inferior al llindar: $|\Delta V_k| < \tau$.

2.  Si l’objectiu és **maximitzar** l’heurística (casos *BCD* o *FC*): L’estabilitat s’assoleix quan el creixement cau per sota del llindar: $\Delta V_k < \tau$.

Si no es detecta cap estabilització abans d’arribar a $K_{max}$, la funció retorna $K_{max}$ com el millor valor per defecte. Un cop determinat el $K$ òptim, el model es reentrena amb aquest valor per fixar els centroides finals.

        Si l'heurística és WCD:
            minimize = Cert
        Si no:
            minimize = Fals
        condition_met = Fals
        per cada k des de 1 fins a max_K:
            Entrenar model KMeans amb K = k
            V_k = Calcular valor de l'heurística (WCD, BCD o FC)
            Si k > 1:
                prev = V_{k-1}
                change = 100 * (V_k - prev) / abs(prev)
                Si minimize és Cert:
                    condition_met = abs(change) < tau
                Sino:
                    condition_met = change < tau
            Si condition_met és Cert:
                K_opt = k - 1
                Retornar K_opt
        K_opt = max_K
        RETORNAR K_opt

#### Filtres i Preprocessament d’Imatge

Introduïm una nova opció a l’algorisme que és el fet de filtrar d’imatges segons diferents criteris. El que es vol aconseguir és que l’algorisme ignori punts que nosaltres decidim que són irrellevants. Això s’aconsegueix “tapant” els píxels que no volem que vegi. Proposem tres filtres per al nostre algorisme, anomenats: *El·líptic*, *HSV* i *KNN*.  
**El·líptic**  
El filtre *el·líptic* agafa la forma d’una el·lipse inscrita en el requadre de la imatge i elimina els píxels fora de l’àrea d’aquesta.  
**HSV**  
Aquest filtre tradueix l’espectre *RGB* de la imatge a *HSV*: *Tonalitat*, *Saturació* i *Valor* o *Brillantor*. Dintre d’aquest espectre és més fàcil reconèixer certs colors característics del que no correspon a l’objecte que volem predir. En concret, creem una *màscara booleana* per a la pell i una altra per al fons de la imatge. Amb les següents fórmules es genera la màscara final:

        Funció és_pell_o_fons(imatge_rgb):
            imatge_hsv = rgbahsv(imatge_rgb)
            h, s, v = imatge_hsv
            és_pell = (h < 0.15) i (s > 0.2) i (v > 0.4)
            és_fons = (v > 0.85) i (s < 0.2)
            retorna imatge_rgb[és_pell o és_fons]
        fi Funció

**KNN**  
El següent filtre empra un algorisme **KNN** per a predir la forma de l’objecte de la imatge, i selecciona els píxels rellevants a l’objecte.  
  
Mostrem com resulten les imatges després de passar per cadascun dels filtres:

![Original](img/k19.webp)

![Sense Filtre](img/k20.webp)

![El·líptic](img/k21.webp)

![HSV](img/k22.webp)

![KNN*](img/k23.webp)

*Segmentació resultant del algorisme kmeans amb els filtres aplicats.*

\* *Dataset* preprocessat amb mostra de 500 píxels per imatge.  
  
Parlem a continuació de les diferències en cost computacional per als filtres emprats. Mostrem el temps d’execució per a una imatge fixada del *dataset*, comptant preprocessament de la imatge esmentada.  

|                     |                     |                                |
|:-------------------:|:-------------------:|:------------------------------:|
|      El·líptic      |         HSV         |             KNN\*              |
| $0.3815 \mathrm{s}$ | $0.7239 \mathrm{s}$ | $2\mathrm{h} + 15\mathrm{min}$ |

Observem que tant el filtre el·líptic com el HSV, no suposen una gran pèrdua de temps,

considerem que l’aportació que fan a la precisió, com comentarem més endavant,

justifica el seu ús. Ara bé, el cas del filtre KNN és extremadament lent pel fet que processa cada píxel individualment,

i en aquest cas, creiem que no hi ha justificació per a fer-lo servir per davant dels altres.  
Proposem, tot i això, que si el conjunt d’imatges és més variat, en el sentit que no només conté roba, pot ser que aquesta mena de filtre si seria útil. A més a més, creiem que per al preprocessament del conjunt de dades seria útil fer servir acceleració GPU, ja que en el càlcul de les prediccions intervenen moltes operacions de distàncies, les quals són aptes per a fer amb GPU.  
  
Ara, prenem el millor model que tenim fins ara:

|                |            |                     |
|:--------------:|:----------:|:-------------------:|
| Inicialització | Heurística | $\%$ Estabilització |
|      K++       |    WCD     |       $19\%$        |

I observem com varía la precisió amb els filtres vs la k màxima:

![Comparativa filtres vs k màxima](img/k24.webp)

Clarament, podem concloure que el *HSV* és el filtre de millor qualitat i eficiència.

#### Poda de Clùsters insignificants

La darrera opció que hem afegit és el que anomenem *% de rebuig de clústers*. És un mètode que es crida després de trobar la millor *k*. Agafa la proporció de píxels que corresponen a cada classe i agafa els centroides que representen a classes les quals la proporció supera el *% de rebuig de clústers*. Si el percentatge és massa restrictiu s’agafa un únic centroide, el que tingui la proporció màxima.  
  
Amb el següent model:

|                |            |                     |        |
|:--------------:|:----------:|:-------------------:|:------:|
| Inicialització | Heurística | $\%$ Estabilització | Filtre |
|      K++       |    WCD     |       $19\%$        |  HSV   |

Observem com varía la precisió amb el % de rebuig de clùsters vs la k màxima:

![Comparativa % rebuig clùsters vs k màxima](img/k25.webp)

Amb aquesta darrera millora, notem un increment de més d’un 10%. Observem que ara sí que té sentit comparar valors de *k* màxima més alts, ja que podem extirpar els que són producte de *overfitting* o els que no representen la imatge en gran mesura.  
  
Després d’alterar paràmetres i comparar diversos models, hem obtingut el millor resultat, amb els següents paràmetres:

|                |            |                     |          |        |                 |
|:--------------:|:----------:|:-------------------:|:--------:|:------:|:---------------:|
| Inicialització | Heurística | $\%$ Estabilització | K Màxima | Filtre | Rebuig Clùsters |
|     First      |     FC     |       $19\%$        |   $5$    |  KNN   |     $27\%$      |

Model amb el qual hem obtingut una precisió del $59.51\%$.

### Millores en l’algorisme KNN

El mètode **KNN** parteix d’una versió clàssica de l’algorisme on s’aplicava la distància *Euclidiana* i el mètode *Flatten* com a mètode d’extracció de característiques. Aquest mètode, en ser un mètode d’aprenentatge supervisat, ja partia d’un *Accuracy* bastant alt, d’entre un 91.89% (amb $k = 2$) i un 82.37% (amb $k = 100$). Tot i això, hem implementat un conjunt de millores i nous paràmetres per tal d’analitzar amb quins d’aquests el model funciona millor (Per fer les proves utilitzarem una $k=6$ que és la que ens dona millors resultats).

Les principals millores implementades són:

- Diferents mètriques de distància

- Diferents mètodes d’extracció de característiques

- Divisió espacial de la imatge

- Reducció de dimensionalitat amb PCA

#### Diferents distàncies

Com que l’algorisme **KNN** classifica una mostra buscant les imatges més semblants, necessita una manera de calcular la *distància* entre dues mostres, ja que aquesta *distància* determina quines imatges es consideren veïns propers. En el nostre codi, aquesta funcionalitat s’implementa principalment a partir de la instrucció:

`dist = cdist(test_features, self.train_data, metric=self.metric)`

La part de calcular les distàncies es realitza amb la funció `cdist()` de la llibreria SciPy, i nosaltres únicament indiquem quina fórmula o mètrica (*metric*) volem utilitzar.

Les distàncies implementades són:

- **Distància Euclidiana:**

  És la distància “normal” entre dos punts, és a dir, la utilitzada en la implementació bàsica del **KNN**. Bàsicament calcula la distància geomètrica entre dos vectors. Aquesta distància és molt útil quan les dades tenen magnituds similars, però, per altra banda, és sensible al soroll, als valors grans i a l’alta *dimensionalitat*.

  La fórmula és la següent:

  $$d(x,y)=\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}$$

- **Distància Manhattan:**

  També anomenada *Cityblock*, consisteix en la suma de les diferències absolutes entre característiques. Això fa que sigui més robusta al soroll i funcioni millor amb vectors grans. De fet, és la mètrica que més millora l’*Accuracy* de les tres implementades (això en el cas d’aplicar només una distància i un mètode, ja que si considerem aplicar millores com la *Divisió espacial* i *PCA*, podem trobar combinacions amb altres distàncies igual de satisfactòries).

  La fórmula és la següent:

  $$d(x,y)=\sum_{i=1}^{n}|x_i-y_i|$$

- **Distància Cosinus:**

  Aquesta distància mesura l’angle entre vectors en lloc de la distància real. Amb això aconsegueix reduir la sensibilitat a la il·luminació i és útil quan importa més la forma del vector que la seva magnitud. Tot i això, pot perdre informació relacionada amb la magnitud dels valors.

  La fórmula és la següent:

  $$d(x,y)=1-\frac{x\cdot y}{||x|| \ ||y||}$$

  En aquest cas, encara que aquesta distància pot no semblar la més idònia, també aconseguim arribar al màxim percentatge de certesa del model si la combinem amb altres millores. Específicament, en les imatges de sota es pot veure com en combinar únicament la distància *Cosinus* amb el mètode *Gray*, a pesar d’obtenir un 90.36% d’encert, en veure la classificació dels 16 primers *socks* (mitjons), observem que el model falla en dues peces de roba que classifica malament. En canvi, si afegim la millora del *PCA*, augmentem l’encert a 92.01% i, com es veu en la segona imatge, les 12 primeres imatges de *socks* surten ben classificades.

  ![Gray + Cosinus + PCA](img/k26.webp)

  ![Gray + Cosinus + PCA](img/k27.webp)

#### Mètodes d’extracció de característiques

Com que el **KNN** no treballa directament amb imatges, cal transformar cada imatge en un vector numèric de *característiques*. Depenent de la qualitat de les *característiques* obtingudes, tindrem una millor o pitjor classificació.

En el codi, el que fem és extreure les *característiques* de cada imatge segons un mètode seleccionat. En pseudocodi seria:

    Per cada imatge:
        Si split està activat:
            Dividir imatge en regions
        Si no:
            Utilitzar la imatge sencera

        Per cada regió:
            Aplicar el mètode d'extracció seleccionat
            Guardar característiques

        Concatenar totes les característiques

Els mètodes implementats són:

- **Mètode Flatten:**

  Aquest mètode converteix tota la imatge en un únic vector *1D*. Per exemple, una imatge $32 \times 32 \times 3$ es converteix en 3072 valors. Això ens ajuda a mantenir tota la informació de la imatge, però, per altra banda, genera una *dimensionalitat* molt alta i és molt sensible al soroll.

- **Mètode Gray:**

  Aplicat al codi gràcies a la funció `rgb2gray` del fitxer `utils.py`, transforma la imatge *RGB* a una escala de grisos, reduint així de 3 canals a 1 sol a partir de la fórmula:

  $$Gray = 0.2989R + 0.5870G + 0.1140B$$

  Aquest és el mètode que millor ens ajuda a augmentar el percentatge d’encert, ja que redueix les dimensions, disminueix el soroll del color i és especialment útil per detectar formes. Conjuntament amb el mètode *Flatten*, són els dos mètodes que independentment de la distància amb què els combinis donen un percentatge d’encert molt alt, de manera que les millores posteriors (com *Divisió espacial* o *PCA*) només es poden observar fàcilment en el resultat numèric i no en les taules d’imatges, ja que com la millora és mínima s’haurien de mostrar totes les imatges.

- **Mètode *Color Probability*:**

  També implementat gràcies a la funció `get_color_prob` del fitxer `utils.py`, aquest mètode transforma cada píxel a l’espai *CIELab*, un espai de color dissenyat perquè la distància entre colors sigui més semblant a la percepció humana.

  A continuació calcula la probabilitat que cada píxel pertanyi als següents colors:

  

  Red, Orange, Brown, Yellow, Green, Blue, Purple, Pink, Black, Grey i White.

  

  El vector final conté les probabilitats mitjanes de cada color.

  Aquest mètode és útil per a roba amb colors distintius i és més robust que utilitzar directament els valors *RGB*. Tot i això, té un cost computacional més elevat i pot perdre precisió en peces amb molts patrons o textures complexes.

  De fet, podem veure com aquest mètode combinat amb la distància *Cosinus* dona un percentatge de certesa bastant baix (un 58.64%). Això ve donat, ja que el mètode ens dona un vector de probabilitats de cada color, mentre que la distància *Cosinus* mesura l’angle entre vectors, però ignora la magnitud. Per exemple, per la distància *Cosinus* el vector \[0.4, 0.8\] i el \[0.1, 0.4\] són pràcticament idèntics, ja que van en la mateixa direcció. Per altra banda, si combinem aquest mètode amb la distància *Manhattan*, podem veure com el percentatge d’encert ja puja una mica més (a un 62.75%). Podem observar aquesta millora en la classificació de la classe *Shorts* (pantalons curts) en les imatges següents:

  ![Color Probability + Manhattan](img/k28.webp)

  ![Color Probability + Manhattan](img/k29.webp)

  Cal recalcar que, si apliquem les millores de la *Divisió espacial* i *PCA*, el percentatge d’encert augmenta considerablement (a un 75.44%). Això és degut al fet que la *Divisió espacial* ajuda a augmentar i especificar més els vectors, fent que aquests ja no apuntin a la mateixa direcció i així la distància *Cosinus* ja no confon tant els vectors. Finalment, el *PCA* també ajuda a eliminar soroll i components poc útils.

- **Mètode Mean:**

  Com el mateix nom indica, calcula la mitjana del color *RGB* de la imatge. Ens retorna un vector de la forma: $$[R_{mean}, G_{mean}, B_{mean}]$$

  Aquest és un mètode molt ràpid i retorna un vector molt petit. Tot i això, també perd molta informació espacial i de textura.

- **Mètode Variance:**

  Aquest mètode es basa a calcular la variància dels píxels. Bàsicament, mesura la dispersió dels valors, de manera que si la roba és uniforme tindrà una variància baixa, mentre que si conté estampats o textures serà alta.

  Es calcula amb la fórmula: $$Var(X)=\frac{1}{N}\sum_{i=1}^{N}(x_i-\mu)^2$$ on:

  - $N$ és el nombre total de píxels,

  - $x_i$ és el valor de cada píxel,

  - $\mu$ és la mitjana dels valors.

  Aquest mètode és senzill i molt ràpid de calcular, a més de ser útil per detectar textures. Tot i això, perd gairebé tota la informació relacionada amb la forma i el color específic de la peça.

  Igual que amb el mètode *Color Probability*, en ser un mètode tan poc específic que retorna un vector d’una única component, si el combinem amb la distància *Cosinus*, el percentatge d’encert serà molt baix, inclús menor que en el cas del *Color Probability* i distància *Cosinus* (serà d’un 11.40%). De la mateixa manera, si combinem aquest mètode amb la distància *Manhattan*, el percentatge d’encert augmenta considerablement (a un 29.61%). Podem veure la millora visualment en les següents imatges de la classe *Flip Flops*:

  ![Variance + Manhattan](img/k30.webp)

  ![Variance + Manhattan](img/k31.webp)

#### Divisió espacial

Donat que una de les limitacions del **KNN** clàssic és que perd informació de posició, una samarreta blava i vermella podria semblar igual que un pantaló blau i vermell si només es mira el color global. Per solucionar-ho, hem implementat la divisió espacial.

Basant-se en el següent pseudocodi:

    Si split està activat:
        Dividir la imatge en dues parts:
            superior
            inferior

        Extreure característiques de cada part
        Concatenar els vectors resultants

Bàsicament, el que fem és aplicar la *Divisió espacial*, que divideix la imatge en una part superior i una part inferior. Després s’extreuen les característiques de cada part i es tornen a concatenar en un únic vector.

Això ens ajuda a diferenciar peces amb distribucions espacials diferents, com per exemple una camisa clara amb pantalons foscos i una samarreta fosca amb una faldilla clara.

En el nostre model, es pot veure com aquesta millora es nota sobretot quan utilitzem models que generalitzen molt les dades inicials (com la *Variance*, el *Color Probability* o el *Mean*) quan estan combinats amb la distància *Cosinus*. A continuació podeu veure una comparació de cada un dels mètodes amb la distància *Cosinus* abans i després d’aplicar la *Divisió espacial*:

![Mean + Cosinus + Split](img/k32.webp)

![Mean + Cosinus + Split](img/k33.webp)

![Variance + Cosinus + Split](img/k34.webp)

![Variance + Cosinus + Split](img/k35.webp)

![Color Probability + Cosinus + Split](img/k36.webp)

![Color Probability + Cosinus + Split](img/k37.webp)

#### Reducció de dimensionalitat amb PCA

Aquesta millora redueix les dimensions mantenint la màxima informació possible. Bàsicament, elimina informació poc rellevant per tal que sigui més fàcil analitzar l’espai de característiques. En el nostre codi ho implementem de la forma:

    PCA(n_components=0.95, random_state=42)

Això significa que apliquem *PCA* mantenint el 95% de la variància de les dades.

De forma conceptual, el *PCA* projecta les dades sobre nous eixos principals segons la fórmula:

$$Z = XW$$

on:

- $X$ són les dades originals,

- $W$ són els components principals,

- $Z$ són les dades reduïdes.

Això ens ajuda a disminuir les dimensions i reduir el soroll, fet que permet que el **KNN** sigui més ràpid i millori la capacitat de generalització del model.

Aquesta tècnica és molt útil en models poc específics quan es combina amb la *Divisió espacial*. Per altra banda, en mètodes com *Flatten* o *Gray*, pot arribar a millorar lleugerament els resultats, però no de manera significativa. Seguidament, podem veure alguns exemples de models poc específics (es mostra la imatge original sense millores i una segona versió amb *PCA* i *Divisió espacial*):

![Amb PCA i Divisió](img/k38.webp)

![Amb PCA i Divisió](img/k39.webp)

A continuació es podran veure diverses matrius de confusió del **KNN** per a poder analitzar la diferència i com afecten les millores a la classificació. En aquestes matrius podem observar de millor manera com, en implementar certes millores, els models passen de confondre moltes peces de roba entre si a confondre només aquelles que s’assemblen molt (com podrien ser les *sandals* i els *flip-flops*).

Les dues últimes imatges corresponen a les dues millors configuracions: amb la primera s’arriba a un 91.82% d’encert i, amb la segona, a un 92.01%.

![Variancia + Cosinus + Divisio + PCA](img/k40.webp)

![Variancia + Cosinus + Divisio + PCA](img/k41.webp)

![Color_Prob + Cosinus + Divisió + PCA](img/k42.webp)

![Color_Prob + Cosinus + Divisió + PCA](img/k43.webp)

![Mean + Cosinus + Divisio](img/k44.webp)

![Mean + Cosinus + Divisio](img/k45.webp)

![Gray + Cosinus + Divisio + PCA](img/k46.webp)

![Gray + Cosinus + Divisio + PCA](img/k47.webp)

## Interfície gràfica

Per a unificar tots els mètodes d’avaluació dels models i el *dataset*, hem decidit crear una interfície gràfica per a generar resultats fàcilment. A continuació mostrem alguns dels mètodes, que ja han estat tractades anteriorment, implementats en la interfície gràfica.

![Cerca](img/k48.webp)

![Resultats de Cerca](img/k49.webp)

![Paràmetres dels Algorismes](img/k50.webp)

![Resultats de Precisió](img/k51.webp)

![Matriu de Confusió](img/k52.webp)

![Opcions d’Estadístiques](img/k53.webp)

![Segmentació d’Imatges](img/k54.webp)

![Estadístiques K-means](img/k55.webp)

![Comparació de Paràmetres](img/k56.webp)

![Comparativa 2d](img/k57.webp)

![Comparativa 3d](img/k58.webp)

*Interfície Gràfica i les seves diferentes pestanyes.*

La interfície ha estat programada sobre el *framework* *PyQt6*. El programa gestiona les diferents etapes del procés per a generar estadístiques i fer proves amb els algorismes. Fàcilment, es poden incloure nous *datasets* canviant el directori des de la seva corresponent pestanya. Es permet inicialitzar els dos algorismes amb mètodes d’acceleració per GPU o paral·lelització CPU. A més, incorpora els resultats del `my-labeling.py` per a la visualització d’estadístiques i resultats qualitatius.

## Conclusió global

En la part corresponent al **KNN**, podem concloure que els mètodes més estables són *Flatten* i *Gray*, ja que generen vectors amb una gran quantitat d’informació i suficientment diferenciats entre si. Això garanteix l’eficàcia de la distància cosinus, perquè les direccions dels vectors dins de l’espai de característiques són prou diferents per discriminar correctament les classes. A més, aquests mètodes preserven informació rellevant relacionada amb la forma, les textures i els patrons espacials de la imatge, fet que facilita la classificació.

Per altra banda, hem observat que mètodes com *Color Probability*, *Mean* o *Variance* retornen vectors amb poca variabilitat, amb poques components o amb components molt similars entre elles. Això provoca que, en combinar-los amb la distància cosinus —que mesura principalment l’angle entre vectors—, la precisió disminueixi considerablement. El motiu és que molts vectors acaben apuntant en direccions molt semblants dins de l’espai de característiques i el model perd capacitat de discriminació entre classes.

També podem concloure que les millores de *PCA* i *Divisió espacial* són especialment útils en aquelles combinacions *mètode + distància* on els vectors resultants són poc específics o contenen poca informació rellevant. La *Divisió espacial* permet generar vectors més detallats, ja que separa la informació de la part superior i inferior de la imatge, augmentant així la capacitat discriminativa del model. D’aquesta manera, la distància cosinus pot diferenciar millor vectors que anteriorment eren gairebé idèntics. Per altra banda, el *PCA* ajuda a reduir el soroll i eliminar components poc significatius, conservant únicament la informació més representativa de les dades.

Observem que les millors configuracions són aquelles que combinen les distàncies euclidiana o Manhattan amb els mètodes *Gray* o *Flatten*, així com la combinació *Gray + Cosinus + Divisió + PCA*. Això es deu al fet que els mètodes *Gray* i *Flatten* preserven una gran quantitat d’informació estructural de la imatge, mentre que les distàncies euclidiana i Manhattan són capaces de comparar adequadament tant la magnitud com les diferències entre components dels vectors. En el cas de la distància cosinus, la incorporació de *PCA* i *Divisió espacial* aconsegueix augmentar la variabilitat angular dels vectors i reduir la redundància de les dades, fet que permet obtenir resultats comparables als de les millors configuracions clàssiques.

Respecte al **KMeans**, hem observat que l’heurística del *Coeficient de Fisher* (`FC`) és la millor, pel fet que intenta tant maximitzar la distància entre les diferents classes com minimitzar la distància entre els punts de la mateixa classe. Sorprenentment, la inicialització *first* ha superat mètodes més complexos com *k++* o *custom*. Una possible hipòtesi per a aquest comportament és que els filtres eliminen la gran majoria de píxels blancs i de color pell; els píxels restants són tots dels colors corresponents a les etiquetes de la imatge. Aquest argument serviria per justificar l’augment de la precisió general del classificador, però no explica per què aquesta inicialització concreta és millor que les altres.

La `max_K` que millor funciona està subjecta a l’ús de la poda de clústers. Si no s’usa la poda de clústers, la millor `max_K` és 3. En canvi, en cas d’aplicar-la, la millor `max_K` es troba entre 4 i 6 depenent del model; el millor model que hem trobat usa una `max_K` de 5.

També hem vist que amb un percentatge d’estabilització d’heurística del 19% i un percentatge de rebuig de clústers del 27% hem pogut maximitzar la precisió en tots els models. El percentatge d’estabilització d’heurística era un valor esperat, ja que suposàvem que el percentatge idoni seria proper al 20% inicial que teníem. Però el fet que el percentatge de rebuig de clústers sigui tan alt, gairebé del 30%, és un resultat que no esperàvem. Quan vam implementar aquest mètode de filtratge, prevíem que un percentatge d’entre el 5% i el 10% produís un millor resultat, però, contràriament al que s’esperava inicialment, una poda de percentatge més elevat produeix millors resultats.

Aplicar un filtre a la imatge abans de processar-la ha estat una gran millora per al classificador **KMeans**. Aquesta millora, però, té una casuística especial respecte a les altres i comporta un cost computacional previ elevat, ja que el filtre de *KNN* requereix més de dues hores abans de poder utilitzar les imatges per al model. Els altres dos filtres implementats sí que poden usar-se durant l’execució del model.

En general, s’ha observat una clara disminució de la precisió del **KMeans** respecte a la del **KNN**. Aquesta diferència era previsible, atès que el **KMeans** és un classificador no supervisat i ha de determinar més d’una etiqueta per cada imatge. Les futures millores que implementaríem es centrarien en el classificador **KMeans** per intentar augmentar-ne la precisió; caldria investigar quins altres mètodes es podrien implementar i quines limitacions presenten.

Finalment, el classificador de roba conjunt presenta una precisió mitjana del 76,44%. Aquest valor reflecteix l’equilibri entre l’alta fiabilitat del **KNN** en la classificació de la forma i la capacitat del **KMeans** per gestionar l’etiquetatge múltiple del color. Malgrat les limitacions intrínseques de l’aprenentatge no supervisat, la integració de tècniques de preprocessament i el filtratge de clústers han permès obtenir un sistema robust i funcional per a la identificació automatitzada de peces de roba.
