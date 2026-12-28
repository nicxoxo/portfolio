# Anàlisi del mercat immobiliari a Barcelona mitjançant tècniques de bootstrap

*Sergi Palau Travé i Nicolás Merayo Martos. Anàlisi de Dades Complexes, UAB, 2025-26.*

*"El mercat immobiliari a Barcelona presenta una dinàmica complexa amb una alta variabilitat de preus i una presència significativa de valors atípics que distorsionen l’anàlisi estadística convencional. L’estadística clàssica, basada en la normalitat paramètrica, sovint resulta insuficient per modelar adequadament aquestes distribucions amb alta asimetria. Aquest estudi proposa una metodologia basada en tècniques de remostreig (Bootstrap paramètric i no paramètric) per dur a terme una inferència estadística sobre els valors dels habitatges. Mitjançant l’ajust de distribucions teòriques a les dades reals i l’avaluació de la correlació entre l’antiguitat de l’edificació i el preu per metre quadrat, hem validat la capacitat d’aquestes eines computacionals per proporcionar diferents estimadors i intervals de confiança més precisos. Els resultats demostren que l’enfocament bootstrap no només supera les limitacions dels models clàssics, sinó que permet una interpretació més fiable de la dinàmica immobiliària en contextos de forta pressió urbana."*

## Introducció

El sector immobiliari en general és un mercat complex, on pot haver-hi preus molt dispersos i molta variabilitat depenent la zona, les característiques o l’antiguitat del pis. En aquest treball ens centrarem en el mercat immobiliari específicament de Barcelona, una zona tensionada i que està cada vegada més gentrificada. L’anàlisi d’aquestes dades és clau per comprendre quins són els factors reals que determinen el valor de mercat d’un habitatge. Quan es violen els supòsits de normalitat, les tècniques de l’estadística clàssica començen a fallar.

Les variables econòmiques reals, com el preu total dels immobles o el preu per metre quadrat, gairebé mai s’ajusten a aquestes distribucions teòriques ideals. A la realitat, és estrany que encaixin perfectament. Això es deu principalment al fet de la presència de pisos de superluxe que distorsionen les mitjanes i variàncies clàssiques.

L’objectiu principal d’aquest projecte és analitzar el comportament del mercat immobiliari a la ciutat de Barcelona. És per això que hem definit dues hipòtesis a estudiar. Per una banda, avaluar i determinar quina distribució teòrica coneguda presenta un millor ajust als preus reals dels habitatges. I, per altra banda, estudiar el grau de correlació entre l’antiguitat de l’edifici i el preu per metre quadrat de l’immoble, amb l’objectiu de verificar si els pisos del nucli antic i gentrificació alteren la lògica clàssica de devaluació per edat.

## Descripció del dataset

El present projecte es basa en l’anàlisi del dataset *Idealista Data Exploration: Barcelona Real Estate*, el qual conté informació sobre una part del mercat immobiliari als diferents barris i districtes de Barcelona. Aquest dataset ha estat obtingut de la pàgina web *Kaggle* [1], creat per Victoriano Mauriño Hernández i actualitzat per última vegada fa dos anys, és a dir hem treballant amb dades d’anuncis immobiliaris fins al 2024.

El fitxer inclou un total de 10106 observacions i 24 variables diferents que permeten caracteritzar les diferents propietats segons el seu preu, ubicació, dimensions i equipament. Gràcies al fet que la informació venia amb dos fitxers amb les dades brutes i netes, no hem hagut de fer cap neteja d’errors de format al model.

Entre altres, aquestes són algunes de les diferents variables descrites al dataset:

- **price**: Preu de venda de l’habitatge (Euros).

- **sq_m_built**: Superfície construïda en metres quadrats ($m^2$).

- **n_bedrooms**: Nombre total d’habitacions de la propietat.

- **neighborhood**: Districte o barri on es troba l’habitatge.

- **year_built**: Any de construcció de l’edifici.

- **lift**: Variable booleana que indica la presència d’ascensor.

- **exterior**: Variable booleana que indica si l’habitatge és exterior.

Per tal de tindre un coneixement profund del nostre conjunt de dades del dataset, l’hem estudiat prèviament per a detectar anomalies i comprendre millor el comportament i la naturalesa del nostre dataset. Una de les coses més importants que havíem de mirar ha sigut com estava distribuït els valors dels diferents pisos, és per això que s’ha generat un histograma de la distribució de la variable `price`.

![Histograma del preu complet](img/v1.webp)

![Histograma del preu acotat fins a 3.000.000 €](img/v2.webp)

Això confirma que la distribució dels preus dels diferents habitatges a Barcelona no és simètrica, de fet, té una forta asimetria cap a la dreta. Podem dir que la majoria dels pisos ronden per una franja de preus petita/mitjana, mentre que els pisos amb preus cada vegada més alts són menys freqüents però molt més extrems. El problema del gràfic de l’esquerra és que, en intentar mostrar absolutament totes les dades, s’allarga l’escala cap a la dreta i es perd visibilitat a on es concentra majoria de les dades. És per això que també hem generat un gràfic acotat a 3.000.000 € per poder visualitzar millor com s’estan distribuint les observacions.

No obstant això, l’anàlisi basada en el valor absolut de l’immoble `price` pot no ser del tot fiable, el preu final està condicionat per les dimensions físiques de l’habitatge. Per exemple, un pis de 150 metres quadrats a un barri normal pot costar el mateix que un piset de 40 metres quadrats al Passeig de Gràcia. Aquest fet impedeix comparar de manera justa el valor real de l’habitatge entre diferents zones. Per solucionar això s’ha definit una nova variable denominada preu per metre quadrat `price_sq_m`.

$$\text{price\_sq\_m} = \frac{\text{price}}{\text{sq\_m\_built}}$$

Amb aquesta nova variable quedarà molt millor reflectit el valor real dels habitatges amb el que analitzar despres les hipotesis

![Histograma del preu per metre quadrat a Barcelona (€/m2).](img/v3.webp)

Abans de començar a implementar una anàlisi del conjunt de dades exhaustivament i dur a terme l’estudi de les nostres hipòtesis mitjançant tècniques Bootstrap, s’ha fet un resum estadístic amb la funció `summary` per a la informació més rellevant d’algunes de les variables importants. El qual, inclou informació sobre els principals quantils, la mitjana i les desviacions estàndard calculades.

    > summary(df[, c("price", "sq_m_built", "price_sq_m", "year_built", "n_bedrooms")])

           price          sq_m_built       price_sq_m      year_built     n_bedrooms    
     Min.   :   25000   Min.   :  19.0   Min.   :  452   Min.   :1710   Min.   : 0.000  
     1st Qu.:  195000   1st Qu.:  65.0   1st Qu.: 2600   1st Qu.:1940   1st Qu.: 2.000  
     Median :  335000   Median :  85.0   Median : 3913   Median :1967   Median : 3.000  
     Mean   :  530461   Mean   : 111.8   Mean   : 4306   Mean   :1957   Mean   : 2.908  
     3rd Qu.:  580000   3rd Qu.: 120.0   3rd Qu.: 5443   3rd Qu.:1974   3rd Qu.: 3.000  
     Max.   :21000000   Max.   :1800.0   Max.   :20642   Max.   :2026   Max.   :17.000 

Aquestes primeres mètriques confirmen que el mercat immobiliari analitzat està altament influenciat per les propietats de luxe, és a dir, valors atípics entre les observacions. Fet que justifica la necessitat de fer una anàlisi més exhaustiva amb tècniques de Bootstrap per a estudiar les diferents hipòtesis sense haver d’assumir que les dades segueixen una distribució normal perfecta.

## Hipòtesi

### Distribució de la variable Preu

Amb l’anàlisi exploratòria del dataset hem observat que la variable preu no es distribueix amb normalitat quasi-segurament. Dins d’aquesta mateixa observació hem vist que les cues de la distribució són de diferent mida, suggerint-nos que la variable podria distribuir-se com una Gamma o log-Normal. Per tant, formulem les següents dues hipòtesis.

$$\left\{
\begin{array}{ll}
H_0: & \text{\texttt{preu} s'ajusta a } \log(N(\mu, \sigma^2)) \\
H_1: & \text{Altrament}
\end{array}
\right.$$

$$\left\{
\begin{array}{ll}
H_0: & \text{\texttt{preu} s'ajusta a } \Gamma(\alpha, \beta) \\
H_1: & \text{Altrament}
\end{array}
\right.$$

### Correlació Any Construcció i Preu

Volem estudiar si l’antiguitat d’un edifici teun impacte real en el seu valor final per metre quadrat. En teoria, els edifics mes nous s’haurien de pagar més cars perque tenen millors materials, equipaments, acabats i eficiencia energetica. No obstant, a Barcelona o a capitals mundials, edifics molt més antics solen estar més centric que tenen preus astronòmics. Es a dir, l’objectiu final es decidir si predomina més que el més nou serà més car, o si els edifics clàssics distorcionen aquesta norma.

Per mesurar matemàticament aquesta relació s’utilitzara el coeficient de Pearson [2] (pàg.46). Plantejarem un Test d’hipotesi de la seguent forma.

$$r_{AB} = \frac{\sum_{i=1}^{n} (a_i - \bar{a})(b_i - \bar{b})}{\sqrt{\sum_{i=1}^{n} (a_i - \bar{a})^2 \sum_{i=1}^{n} (b_i - \bar{b})^2}}$$

$$\left\{
\begin{array}{ll}
H_0: & r_{AB} = 0 \\
H_1: & r_{AB} > 0
\end{array}
\right.$$

La hipòtesi nul·la ($H_0$) afirma que la correlació és nul·la, es a dir, l’any de construcció i el preu per metre quadrat són totalment independents i no tenen cap relació lineal. En contrast de la hipòtesi alternativa ($H_1$) afirma que la correlació és més gran que zero. A mesura que avança l’any de construcció, el preu per metre quadrat augmenta.

## Descripció de tècniques

### Kolmogorov-Smirnov i Lilliefors

Per a la prova de l’assumpció de log-normalitat en la variable $preu$ emprem el test de bondat d’ajust de Lilliefors sobre la variable $\log(preu)$. Fem servir aquesta sobre Kolmogorov-Smirnov per a controlar l’error de tipus II. Aquest test ve implementat en el paquet de R "nortest" sota el nom "lillie.test". Proporciona el valor de l’estadístic $D$ i el p-valor, on $D = \max_x|F_n(x)-\hat F(x)|$. [5]

A causa de la forta asimetria de la distribució de preus per culpa de l’alt nombre de pisos de luxe, els tests clàssics que assumeixen una distribució Normal no ens serveixen. Per resoldre això, introduïm el Bootstrap com una eina ideal per a dur a terme inferència sobre les hipòtesis.

Es poden seguir dos enfocaments conceptualment diferents en funció del que estiguem suposats assumir. El Bootstrap **No Paramètric** [3], en la qual no tenim la necessitat de treballar amb cap distribució concreta; i el Bootstrap **Paramètric** [4], on hem de decidir una distribució concreta la qual estimem que podrien seguir les nostres dades.

### Bootstrap No Paramètric

Amb aquest mètode, no fem cap suposició sobre si els preus/m2 segueixen una distribució concreta. El procediment del Bootstrap No Paramètric està basat en els següents passos:

1.  Es consideren les dades de la mostra original com la millor aproximació de la població real.

2.  S’extreu un element a l’atzar del conjunt de dades, es registren els seus valors i es torna a introduir immediatament. Aquest procés es repeteix de forma iterativa fins a assolir la mida de la mostra original ($n = 10.106$).

3.  El pas anterior es replica un nombre elevat N de vegades. S’obtenen així bases de dades artificials independents, cadascuna amb el nombre original d’observacions.

4.  Per a cadascun dels conjunts generats, es calcula l’estadístic d’interès ($\hat{\theta}^*_i$). D’aquesta manera, s’obté una distribució formada per N estimacions de l’estadístic: $(\hat{\theta}^*_1, \hat{\theta}^*_2, \dots, \hat{\theta}^*_B)$.

5.  S’ordenen les estimacions obtingudes de menor a major. L’interval de confiança (IC) al $\gamma \%$ es construeix mitjançant el mètode dels percentils. O bé, construïm un Test d’hipòtesi amb el que ens interessi treballar.

### Bootstrap Paramètric

Ara, en canvi, sí que assumim que les dades segueixen una distribució coneguda. En lloc de treballar directament amb els pisos reals, s’utilitzen per configurar la distribució.

1.  Decidim a partir d’un estudi qualitatiu amb quina distribució intentarem treballar.

2.  Faig servir la meva mostra real per calcular els paràmetres d’aquesta distribució. Per exemple, en el cas d’una Normal, calculo la mitjana $\hat{\mu}$ i la desviació estàndard $\hat{\sigma}$).

3.  Mitjançant funcions com `rnorm()`, `rlnorm()`, etc. a R, creem les 10.106 observacions (la mida de la mostra original) d’aquesta distribució escollida i ho repetim N vegades per tindre les diferents bases de dades.

4.  Igual que en el mètode no paramètric, es calcula l’estadístic d’interès a cada mostra artificial i ja es pot construir l’interval de confiança o el test.

## Resultats de l’anàlisi

### Distribució de la variable Preu

En el codi 1 fem un test de Lilliefors per al $\log(preu)$ i fem bootstrap no paramètric per al test Kolmogorov-Smirnov amb la funció de distribució de $\Gamma(\alpha, \beta)$. Per motius computacionals, per a ajustar les dades originals a una distribució $\Gamma$ hem fet una estimació del parell $(\alpha, \beta)$, la qual ha estat: $$\hat\alpha = \frac{\hat\mu^2}{\hat\sigma^2} \quad\quad\quad\quad
    \hat\beta = \frac{\hat\mu}{\hat\sigma^2}$$ Obtinguda del Mètode dels Moments igualant els moments teòrics de $\Gamma$ amb els mostrals.

Del codi obtenim els següents resultats:

| **Test**     |  **Estadístic**   |     **p-valor**      |
|:-------------|:-----------------:|:--------------------:|
| Lilliefors   |  $D = 0.045355$   | $< 2.2\cdot10^{-16}$ |
| Boot amb K-S | $t_0 = 0.2555702$ |         $0$          |

Resultats de Lilliefors i Bootstrap per hipòtesis 1.

Clarament, es rebutgen ambdues proves i, per tant, les dues hipòtesis nul·les. És d’esperar que les dades no s’ajustin exactament a les distribucions que proposem, pel fet que tenim més de $10000$ mostres. Tot i això, com els estadístics dels tests observen la distància vertical entre les distribucions empíriques i teòriques, podem assumir que s’ajusta millor la log-normal.

Per a confirmar aquesta assumpció, ajustem models per a les dues distribucions amb la màxima log-versemblança. Observem també el criteri d’informació de Akaike (AIC) per a estimar la pèrdua d’informació en els models.

Executant el codi 2, obtenim els següents resultats:

| **Model**  | **Log-Versemblança** |  **AIC**   |
|:-----------|:--------------------:|:----------:|
| Log-normal |     $-141734.5$      | $283473.0$ |
| Gamma      |     $-145016.7$      | $290037.4$ |

Resultats de comparació per bondat d’ajust de la variable *preu*.

### Correlació Any Construcció i Preu

Per dur a terme el Test d’Hipòtesis sobre la correlació entre l’any de construcció i el preu per metre quadrat ($H_0: r_{AB} = 0$ vs $H_1: r_{AB} > 0$), s’ha optat per aplicar un enfocament de Bootstrap No Paramètric al codi 3 . A part, hem volgut fer un interval de confiança de les mostres generades amb el bootstrap sobre la distribució del Coeficient de correlació $r$, aquest ens mostra els seguents valors:

- **Correlació observada ($\hat{r}$):** $-0.1169$

- **Error Estàndard ($SE$):** $0.01075$

- **Interval de Confiança (95%):** $[-0.137, -0.095]$

![Distribució de l’interval de confiança al 95% del coeficient de correlació.](img/v4.webp)

![Distribució del coeficient de correlació mitjançant el Test d’Hipotesi.](img/v5.webp)

Al gràfic de la esquerra, el fet que tot l’interval de confiança es trobi per sota de zero confirma, amb un 95% de confiança, l’existència d’una relació inversa entre l’antiguitat del pis i el seu preu. A mesura que l’any de construcció augmenta (és a dir, a mesura que el pis és més nou), el preu per metre quadrat tendeix a disminuir lleugerament. Això contrasta amb la hipòtesi inicial que els edificis nous serien més cars, i suggereix que la localització cèntrica distorsiona la relació esperada.

Per altra banda a la de la dreta, el valor observat estigui tan allunyat del centre de la distribució (on es concentra la densitat de probabilitat sota l’atzar) és una evidència visual contundent que ens permet rebutjar la hipòtesi nul·la d’independència entre l’antiguitat de l’edifici i el seu preu.

## Conclusions

Respecte a la variable preu i la seva distribució, el fet de comparar amb dues distribucions conegudes ens aporta una idea de com es comporta el preu d’un habitatge segons les diferents qualitats de la propietat. En aquest cas, enfrontar una log-normal amb una gamma, ens facilita la interpretació de com el preu variarà amb les variables booleanes i categòriques.

Més concretament, la diferència és que en la log-normal la variació en el preu és multiplicativa i en la gamma és additiva. Suposem, per facilitat d’un exemple, que tenim un feature booleà que determini si la propietat té terrassa o no, similarment a *lift*.

Si agaféssim dues observacions en diferents barris amb una diferència de preu ben coneguda, com, ara bé: Nou Barris i Pedralbes, on sabem que a Pedralbes generalment és més alt el preu. El fet de tenir terrassa o no, sota la distribució gamma, aporta un increment del preu additiu, és a dir, suma una quantitat fixada sobre el preu base. Sota la distribució log-normal, aquest increment és multiplicatiu, es pot interpretar com un increment percentual del preu base.

Aleshores, ara sabem que en la realitat, els increments de preu segons la descripció de la propietat s’apropen més a un increment percentual que un additiu.

Assumir que el preu d’una propietat segueix la distribució log-normal també té sentit si ho mirem des del punt de vista de l’estadística descriptiva. Comparant la mediana i la mitjana, vegeu l’output del summary, observem una diferència d’uns 200000€ aproximadament entre els dos estimadors.

Aquest fet s’ajusta perfectament a la nostra assumpció d’una distribució asimètrica com és la log-normal. Això ens diu que per parlar del preu usual d’una propietat, fer servir la mitjana aritmètica dona el mateix pes a les propietats exclusives amb preus extremadament elevats. Quan veiem que la major part del preu realment s’acumula entorn de la mediana.

A partir del fet que el test de Lilliefors ha rebutjat la hipòtesi de la log-normal, podem extreure informació sobre com es comporta realment el mercat. En concret podem conjecturar que la variable preu que se’ns presenta és un conglomerat de la distribució dels preus en els diferents mercats per barri. En conclusió, la distribució de la variable preu probablement és una combinació de diferents distribucions log-normals, cadascuna representant la realitat del preu a cada barri. Es pot pensar com que a cada barri existeix un preu (normal) i alhora existent propietat exclusiva amb preus més elevats, però propis de cada zona. En combinar aquestes dades, estem assumint que els valors atípics en tota Barcelona cauen en un rang que per algun barri és la seva mediana de preu.

Els resultats del test de correlació aporten una de les conclusions més interessants del projecte. La nostra lògica ens suggeria que els edificis més nous haurien de tenir un preu per metre quadrat superior a causa de la millor planificació de la construcció, materials més nous i amb més qualitat i sobretot la millor planificació en l’eficiència energètica. No obstant això, l’estadístic calculat ens ha permès rebutjar la nostra hipòtesi i confirmar l’existència d’una relació inversa.

Això significa que, en el mercat immobiliari de Barcelona, a mesura que un edifici és més nou, el seu preu per metre quadrat tendeix a disminuir lleugerament. Això s’explica per la dinàmica urbana i el fenomen de la gentrificació de la ciutat. Els pisos més antics es concentren en el casc antic i en les zones més cèntriques i demandades, on el valor de la ubicació i l’atractiu arquitectònic clàssic distorsionen per complet les nostres hipòtesis de la devaluació per edat. Cal recalcar que aquesta conclusió engloba el comportament general de tota Barcelona, és molt probable que aquesta relació canviés de signe si l’anàlisi es dugués a terme barri per barri. L’efecte de la localització interacciona directament amb l’efecte de l’antiguitat.

Tot i haver confirmat una relació inversa, el coeficient obtingut (-0.1169) és bastant proper al zero, és una correlació estadísticament feble encara que continua sent significativa. Si bé l’antiguitat de l’edifici influeix en la disminució del preu per metre quadrat, està lluny de ser l’únic factor determinant, altres característiques també poden agafar un paper important.

En aquest sentit, l’elecció del Bootstrap ha estat clau per no extreure conclusions errònies. Si haguéssim aplicat l’estadística clàssica assumint una distribució normal, la forta presència de pisos nous de superluxe haurien pogut falsejar el coeficient cap a valors positius.

En conclusió, aquest estudi posa de manifest que l’anàlisi d’un mercat tan complex i tensionat com el de Barcelona requereix eines d’inferència estadístiques capaces de gestionar l’alta asimetria i la influència dels valors atípics. Les tècniques de Bootstrap, tant en el seu enfocament paramètric com no paramètric, han funcionat bé com a alternativa l’estadística clàssica. Gràcies a aquestes eines computacionals, s’ha pogut validar, d’una banda, que els preus dels habitatges s’ajusten millor a una distribució log-normal, cosa que implica que les millores o característiques d’una propietat es tradueixen en increments percentuals i multiplicatius sobre el valor base, coherent amb la gran distorsió que els pisos de superluxe causen sobre la mitjana aritmètica. D’altra banda, l’anàlisi de correlació ha permès demostrar que a Barcelona existeix una relació inversa on el pes de la localització cèntrica acaben dominant per sobre de la novetat de la construcció. En definitiva, la recerca consolida el mètode Bootstrap com una eina d’anàlisi fonamental per interpretar de manera més robusta i fiable el comportament del sector immobiliari a Barcelona.

## Bibliografia web

[1] Mauriño Hernández, V. (s.f.). *Idealista Barcelona Raw Scraped Data*. Kaggle, de <https://www.kaggle.com/datasets/victorianomh/idealista-barcelona-raw-scraped-data>

[2] Fernández Fontelo, A. (2025). *Anàlisi de Dades Complexes: 1 Multiple Regression Models* [Diapositives de PowerPoint]. Apunts de l’assignatura, Universitat Autònoma de Barcelona, Campus Virtual

[3] Puig, P. (s.f.). *4- Bootstrap: Non-parametric* [Diapositives de PowerPoint]. Apunts de l’assignatura Anàlisi de dades complexes, Universitat Autònoma de Barcelona, Campus Virtual

[4] Puig, P. (s.f.). *4- Bootstrap: Parametric* [Diapositives de PowerPoint]. Apunts de l’assignatura Anàlisi de dades complexes, Universitat Autònoma de Barcelona, Campus Virtual

[5] Lilliefors, H. W. (1967). On the Kolmogorov-Smirnov Test for Normality with Mean and Variance Unknown. Journal of the American Statistical Association, 62(318), 399–402.

## Apèndix

**Codi 1. Test d'hipotesis 1**

```r
library(tidyverse)
library(nortest)
library(boot)
library(MASS)

df <- clean_data

preu <- df$price[df$price > 0 & !is.na(df$price)]

log_preu <- log(preu)

test_log_normal <- lillie.test(log_preu)

cat("Test ajust normalitat\n")
print(test_log_normal)


# Bondat d'ajust Gamma

precios <- preu

media_orig <- mean(precios)
var_orig <- var(precios)

shape_orig <- (media_orig^2) / var_orig
rate_orig <- media_orig / var_orig
par_iniciales <- c(shape = shape_orig, rate = rate_orig)

# Funció per k-s amb dades simulades
calcular_ks <- function(datos_sim, parametros) {
  m <- mean(datos_sim)
  v <- var(datos_sim)
  
  sh_sim <- (m^2) / v
  rt_sim <- m / v
  
  test_ks <- ks.test(datos_sim, "pgamma", shape = sh_sim, rate = rt_sim)
  return(test_ks$statistic)
}

# Genera mostres aleatories de gamma
generar_gamma <- function(datos_orig, parametros) {
  n <- length(datos_orig)
  return(rgamma(n, shape = parametros["shape"], rate = parametros["rate"]))
}

set.seed(42) 
resultados_boot <- boot(
  data = precios, 
  statistic = calcular_ks, 
  R = 1999, 
  sim = "parametric", 
  ran.gen = generar_gamma, 
  mle = par_iniciales 
)

ks_observado <- resultados_boot$t0
ks_simulados <- resultados_boot$t

p_valor_gamma_boot <- mean(ks_simulados >= ks_observado)

cat("\n--- TEST DE BONDAD DE AJUSTE GAMMA (Librería boot - Momentos) ---\n")
cat("Estadístico KS observado (t0):", ks_observado, "\n")
cat("p-valor (Bootstrap):", p_valor_gamma_boot, "\n")
```

**Codi 2. Comparació models hipòtesis 1**

```r
library(tidyverse)
library(fitdistrplus) 

df <- CLEAN_DATA
precios <- df$price[df$price > 0 & !is.na(df$price)]

# Ajustem models log-normal i gamma
fit_lognormal <- fitdist(precios, "lnorm")
fit_gamma     <- fitdist(precios, "gamma", method = "mme") # O "mme" si l'optimitzador dona error

print(summary(fit_lognormal))
print(summary(fit_gamma))

cat("--- COMPARACIÓ DE VERSEMBLANÇA I AIC ---\n")
cat("Log-Likelihood Log-normal:", fit_lognormal$loglik, " | AIC:", fit_lognormal$aic, "\n")
cat("Log-Likelihood Gamma:     ", fit_gamma$loglik, " | AIC:", fit_gamma$aic, "\n")
```

**Codi 3. Script Hipotesi Correlacio Any/Preu**

```r
df <- clean_data
df$price_sq_m <- df$price / df$sq_m_built


n <- nrow(df)
B <- 1999

r_observat <- cor(df$year_built, df$price_sq_m, method = "pearson")
cat("La correlació de Pearson observada a la mostra és: ", r_observat, "\n")

set.seed(123)
valors_r_boot <- numeric(B)

for (i in 1:B) {
  indexs_boot <- sample(1:n, size = n, replace = TRUE)
  mostra_boot <- df[indexs_boot, ]
  valors_r_boot[i] <- cor(mostra_boot$year_built, mostra_boot$price_sq_m, method = "pearson")
}

se_bootstrap <- sd(valors_r_boot)
cat("L'Error Estàndard estimat per Bootstrap és: ", se_bootstrap, "\n")

ic_percentils <- quantile(valors_r_boot, probs = c(0.025, 0.975))
cat("Interval de Confiança (95%) per Percentils: [", ic_percentils[1], ", ", ic_percentils[2], "]\n")

set.seed(123)
valors_r_h0 <- numeric(B)

for (i in 1:B) {
  anys_h0 <- sample(df$year_built, size = n, replace = FALSE)
  valors_r_h0[i] <- cor(anys_h0, df$price_sq_m, method = "pearson")
}

p_valor_bilateral <- 2 * min(sum(valors_r_h0 >= r_observat), sum(valors_r_h0 <= r_observat)) / B
cat("El P-valor bilateral és: ", p_valor_bilateral, "\n")


hist(valors_r_boot, breaks=40, col="skyblue", border="white",
     main="Distribució Bootstrap de la Correlació", 
     xlab="Coeficient de Correlació (r)")
abline(v=r_observat, col="blue", lwd=3, lty=2)
abline(v=ic_percentils, col="red", lwd=3, lty=1)
legend("topright", legend=c("r observat", "IC 95%"), 
       col=c("blue", "red"), lty=c(2,1), lwd=2)


hist(valors_r_h0, breaks=40, col="lightgrey", border="white",
     main="Distribució sota H0 (Permutació)", 
     xlab="Correlació (r) si H0 és certa",
     xlim = range(c(valors_r_h0, r_observat))) 

abline(v=r_observat, col="red", lwd=3) 
legend("topright", legend="r observat", col="red", lty=1, lwd=2)
```
