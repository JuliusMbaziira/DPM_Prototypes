/******************************************************************************************************
// This code includes OpenMP parallelism for the Free cooling 3D particle system
/******************************************************************************************************
*
* @file    main.cpp
* @author  Julius Mbaziira <j.mbaziira@gmail.com>
* @brief   Model for the educational 3-D Discrete Particle Method Linked List (DPM-LL) demonstrator.
*
*******************************************************************************************************/
//-----------------------------------------------------------------------------------
/**************************************************************************************
* FREE-COOLING GRANULAR GAS — SIMULATION OVERVIEW
*
* Physical picture
* ----------------
*   - A dilute assembly of identical spheres moves inside a box.
*   - Particles collide inelastically via a linear spring + dashpot contact:
*         F_n = k * delta  +  gam * v_rel_n
*     where  delta > 0 only when discs overlap.
*   - After each collision part of the kinetic energy is dissipated;
*     granular temperature  T_g(t)  therefore decays with time ("free cooling").
*
* Classic Haff law (rough guide)
* ------------------------------
*     T_g(t)  ~=  T_g(0) / ( 1 + t / tau_H )^2
*     tau_H   =  ( 2 * d ) / ( z * ( 1 - e^2 ) )        [Haff 1983]
*   Symbols:
*       d  : diameter            ( = 2 * radius )
*       e  : normal restitution coef. (linked to k and gam)
*       z  : average collision rate per particle
*
* How the code realises this
* --------------------------
*   - No energy is injected (gravity may be zero, walls are elastic).
*   - Dashpot term  gam * v_rel_n  removes energy during impacts.
*   - Solver records kinetic energy; Haff-like decay is written to
*     the CSV file  simulation_energy.csv .
*
* User "knobs"
* ------------
*   N, radius, density, k, gam, dt, domainSize, tMax   (see parameter list below).
*
* References
* ----------
*   P. K. Haff, "Grain flow as a fluid-mechanical phenomenon",
*   Journal of Fluid Mechanics, 134, 401-430 (1983).
**************************************************************************************/
//-----------------------------------------------------------------------------------
/********************************************************************************************
 * THE 3-D DISCRETE PARTICLE METHOD  Linked List (DPM-LL) DEMO
 *
 * Particle model
 * --------------
 *   - Spheres with identical radius  =  radius
 *   - Mass m = rho * pi * R^2     (rho = density, pi = 3.14159…)
 *
 * Contact model
 * -------------
 *   Normal spring–dashpot
 *       F_n = k * delta  +  gam * v_rel_n
 *   where
 *       delta      = (R_1 + R_2) – |r_1 – r_2|            (overlap)
 *       v_rel_n    = (v_1 – v_2) dot n                    (normal relative vel.)
 *
 * Integrator
 * ----------
 *   Velocity-Verlet, implemented inside DPM::solve().
 *
 * Units
 * -----
 *   SI everywhere (m, kg, s).  In 3-D the mass = rho * volume.
 *
 * Main knobs (control parameters)
 * --------------------------------
 *   N          number of discs
 *   radius     particle radius
 *   density    material density (kg * m^-3 in 3-D analogue)
 *   k          spring stiffness (N * m^-1)
 *   gam        dashpot coeff.   (N * s * m^-1)
 *   dt         time step (s)
 *
 * Domain
 * ------
 *   Cubic:  domainSize = { xmin, ymin, zmin, xmax, ymax, zmax }
 *   Six flat walls at those bounds, normals point *into* the domain.
 ********************************************************************************************/
 
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <random>
#include <string>
#include <chrono>
#include <algorithm>
#include <iomanip> 
#include <omp.h>   

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// Particle structure
struct Particle {
    double m;
    double a;
    std::vector<double> r; // position: {x, y, z}
    std::vector<double> v; // velocity: {vx, vy, vz}
    std::vector<double> f; // force: {fx, fy, fz}
};

// Wall structure
struct Wall {
	std::vector<double> point;
	std::vector<double> normal;

	Wall(std::vector<double> pt, std::vector<double> nrm) : point(pt), normal(nrm) {}
};

// Function to compute particle volume
double computeParticleVolume(double radius) {
	return (4.0 / 3.0) * M_PI * std::pow(radius, 3);
}

// Function to compute particle mass
double computeParticleMass(double density, double volume) {
	return density * volume;
}

// Neighbor offsets for cell interaction checks
static const std::vector<std::vector<int>> NBS_mask = {
    {0, 0, 0},   // target cell
    {-1, 0, 0},  {0, -1, 0},  {0, 1, 0},   {0, 0, -1},  {0, 0, 1},
    {-1, -1, 0}, {-1, 1, 0},  {-1, 0, -1}, {-1, 0, 1},  {0, -1, -1},
    {0, 1, -1},  {-1, -1, -1},{1, -1, 0}
};

// PARA_RANGE: Function to distribute integer range [start,end] among the OMP threads ...
inline int min_int(int x, int y) { return (x < y)? x : y; }
// ...
void para_range(int start, int end, int nthreads, int tid,
                int &iStart, int &iEnd)
{
    int totalSize = end - start + 1;
    int chunk     = totalSize / nthreads;
    int remainder = totalSize % nthreads;

    iStart = start + tid * chunk + min_int(tid, remainder);
    iEnd   = iStart + chunk - 1;
    if (tid < remainder) iEnd++;

    if (iEnd > end) iEnd = end;
}

// Function to write particles in parallel
void writeParticlesInParallel(const std::string & filename, const std::vector<Particle> &p, double t)
{
    int N = (int)p.size();

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nthreads = omp_get_num_threads();

        int iStart, iEnd;
        para_range(0, N - 1, nthreads, tid, iStart, iEnd);

        // Construct a file name that includes the thread ID
        std::string fname = filename
                            + std::to_string(tid)
                            + "_t="
                            + std::to_string(t)
                            + ".csv";

        std::ofstream ofs(fname);
        if (!ofs.is_open()) {
            std::cerr << "Thread " << tid
                      << " failed to open file " << fname << "\n";
        } else {
            ofs << "ParticleID,X,Y,Z,VelocityX,VelocityY,VelocityZ,Radius,TimeStep\n";
            for (int i = iStart; i <= iEnd; i++) {
                // Snapshot CSV line p[i].r[0], p[i].v[0], etc....
                ofs << i << ","
                    << p[i].r[0] << "," << p[i].r[1] << "," << p[i].r[2] << ","
                    << p[i].v[0] << "," << p[i].v[1] << "," << p[i].v[2] << ","
                    << p[i].a    << "," << t << "\n";
            }
            ofs.close();
            std::cout << "Thread " << tid
                      << " wrote " << (iEnd - iStart + 1)
                      << " particles to " << fname << "\n";
        }
    } // end parallel region
}

// Function to compute total kinetic energy
double computeTotalKineticEnergy(const std::vector<Particle>&p) {
    double totalKE = 0.0;
    // Parallel reduction for total KE
#pragma omp parallel for reduction(+:totalKE)
    for (int i = 0; i < (int)p.size(); i++) {
        double speedSq = p[i].v[0] * p[i].v[0] + p[i].v[1] * p[i].v[1] + p[i].v[2] * p[i].v[2];
        totalKE += 0.5 * p[i].m * speedSq;
    }
    return totalKE;
}

// Apply periodic boundaries
inline void applyPeriodicBoundary(double& coord, double L) {
    coord = fmod(coord, L);
    if (coord < 0) coord += L;
}

// Compute particle-particle forces with atomic updates to avoid race conditions
void computeParticleParticleForces(std::vector<Particle>&p, int i, int j, double k, double gam, const std::vector<double>&domainSize) {
    std::vector<double> branch(3);
    for (int d = 0; d < 3; d++)
        branch[d] = p[i].r[d] - p[j].r[d];

    // Minimum image convention
    for (int d = 0; d < 3; d++) {
        double L = domainSize[3 + d];
        if (branch[d] > 0.5 * L) branch[d] -= L;
        else if (branch[d] < -0.5 * L) branch[d] += L;
    }

    double distSq = branch[0] * branch[0] + branch[1] * branch[1] + branch[2] * branch[2];
    double eqDist = p[i].a + p[j].a;
    if (distSq < eqDist * eqDist) {
        double dist = std::sqrt(distSq);
        double overlap = eqDist - dist;
        std::vector<double> normal(3);
        for (int d = 0; d < 3; d++) normal[d] = branch[d] / dist;

        std::vector<double> vRel(3);
        for (int d = 0; d < 3; d++) vRel[d] = p[i].v[d] - p[j].v[d];

        double vRel_normal = vRel[0] * normal[0] + vRel[1] * normal[1] + vRel[2] * normal[2];
        double normalForce = k * overlap - gam * vRel_normal;

        // Atomic updates to avoid race conditions on forces
        for (int d = 0; d < 3; d++) {
            double forceComp = normalForce * normal[d];
#pragma omp atomic
            p[i].f[d] += forceComp;
#pragma omp atomic
            p[j].f[d] -= forceComp;
        }
    }
}

// Output CSV for Paraview
void outputCSVForParaview(const std::string & filename, const std::vector<Particle>&p, double timestep) {
    std::ofstream outFile(filename);
    if (!outFile.is_open()) {
        std::cerr << "Failed to open " << filename << " for writing.\n";
        return;
    }
    // Set precision
    outFile << std::fixed << std::setprecision(15);
    outFile << "ParticleID,X,Y,Z,VelocityX,VelocityY,VelocityZ,Radius,TimeStep\n";
    for (size_t i = 0; i < p.size(); i++) {
        outFile << i << "," << p[i].r[0] << "," << p[i].r[1] << "," << p[i].r[2] << ","
            << p[i].v[0] << "," << p[i].v[1] << "," << p[i].v[2] << ","
            << p[i].a << "," << timestep << "\n";
    }
    outFile.close();
}

// Adjust center of mass velocity
void adjustCoMVelocity3D(std::vector<Particle>&p) {
    std::vector<double> V_com(3, 0.0);
    double totalMass = 0.0;

    for (auto& part : p) {
        V_com[0] += part.v[0] * part.m;
        V_com[1] += part.v[1] * part.m;
        V_com[2] += part.v[2] * part.m;
        totalMass += part.m;
    }
    for (int d = 0; d < 3; d++) V_com[d] /= totalMass;

#pragma omp parallel for
    for (int i = 0; i < (int)p.size(); i++) {
        p[i].v[0] -= V_com[0];
        p[i].v[1] -= V_com[1];
        p[i].v[2] -= V_com[2];
    }
}

// Initialize particles in 3D
std::vector<Particle> initializeParticles3D(int N, double radius, const std::vector<double>&domainSize, double density) {
    double particleVolume = (4.0 / 3.0) * M_PI * std::pow(radius, 3);
    double particleMass = density * particleVolume;
    int N1 = (int)std::ceil(std::cbrt((double)N));

    std::vector<Particle> p(N);
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<> dis(-0.1, 0.1);

    double Lx = domainSize[3];
    double Ly = domainSize[4];
    double Lz = domainSize[5];

    for (int i = 0; i < N; i++) {
        p[i].m = particleMass;
        p[i].a = radius;
        p[i].r.resize(3);
        p[i].v.resize(3);
        p[i].f.resize(3, 0.0);

        int ix = i % N1;
        int iy = (i / N1) % N1;
        int iz = i / (N1 * N1);

        p[i].r[0] = Lx * (ix + 1.0) / (N1 + 1.0);
        p[i].r[1] = Ly * (iy + 1.0) / (N1 + 1.0);
        p[i].r[2] = Lz * (iz + 1.0) / (N1 + 1.0);

        double vx = 100 * 0.02 * (dis(gen));
        double vy = 100 * 0.02 * (dis(gen));
        double vz = 100 * 0.02 * (dis(gen));

        p[i].v[0] = vx;
        p[i].v[1] = vy;
        p[i].v[2] = vz;
    }

    return p;
}

// The DPM3D time stepping function with OpenMP
void DPM3D(const std::string & name, const std::vector<double>&domain, int saveCount, double dt, double tMax,
    double k, double initial_gam, double final_gam, const std::vector<double>&gravity,
    std::vector<Particle>&p, double dissipationSwitchTime)
{
    double Lx = domain[3], Ly = domain[4], Lz = domain[5];
    double cellSize = 2.0 * p[0].a;
    int numCellsX = std::max(1, (int)std::ceil(Lx / cellSize));
    int numCellsY = std::max(1, (int)std::ceil(Ly / cellSize));
    int numCellsZ = std::max(1, (int)std::ceil(Lz / cellSize));

    double gam = initial_gam;

    std::ofstream energyFile(name + "_energy.csv");
    energyFile << "Time,TotalKineticEnergy\n";

    int numParticles = (int)p.size();
    std::vector<int> Head(numCellsX * numCellsY * numCellsZ, -1);
    std::vector<int> Next(numParticles, -1);

    int stepCount = 0;
    for (double t = 0; t <= tMax; t += dt, stepCount++) {
        if (t > dissipationSwitchTime) gam = final_gam;

        // Half-step velocity update
#pragma omp parallel for
        for (int i = 0; i < numParticles; i++) {
            for (int d = 0; d < 3; d++)
                p[i].v[d] += (p[i].f[d] / p[i].m) * (0.5 * dt);
        }

        // Position update + periodic boundary
#pragma omp parallel for
        for (int i = 0; i < numParticles; i++) {
            for (int d = 0; d < 3; d++)
                p[i].r[d] += p[i].v[d] * dt;
            applyPeriodicBoundary(p[i].r[0], Lx);
            applyPeriodicBoundary(p[i].r[1], Ly);
            applyPeriodicBoundary(p[i].r[2], Lz);
        }

        // Reset forces and apply gravity
#pragma omp parallel for
        for (int i = 0; i < numParticles; i++) {
            for (int d = 0; d < 3; d++)
                p[i].f[d] = gravity[d] * p[i].m;
        }
        
        // Build linked list - needs thread-safety  
        // Shared arrays: Head[], Next[]
        std::fill(Head.begin(), Head.end(), -1);
        std::fill(Next.begin(), Next.end(), -1);

#pragma omp parallel for
        for (int i = 0; i < numParticles; i++) {
            int cellX = ((int)std::floor(p[i].r[0] / cellSize)) % numCellsX;
            int cellY = ((int)std::floor(p[i].r[1] / cellSize)) % numCellsY;
            int cellZ = ((int)std::floor(p[i].r[2] / cellSize)) % numCellsZ;
            int cellIndex = cellX + numCellsX*(cellY + numCellsY*cellZ);

            // Race condition if multiple threads do Head[cellIndex] at once
            // So we do an atomic capture or a #pragma omp atomic capture
#pragma omp atomic capture
            {
               Next[i] = Head[cellIndex];
               Head[cellIndex] = i;
            }
        }

        // Compute particle forces in parallel
        // Linearize the cell triple-nested loop
        int totalCells = numCellsX * numCellsY * numCellsZ;

#pragma omp parallel for schedule(dynamic)
        for (int cellIndex = 0; cellIndex < totalCells; cellIndex++) {
            int cz = cellIndex / (numCellsX * numCellsY);
            int rem = cellIndex % (numCellsX * numCellsY);
            int cy = rem / numCellsX;
            int cx = rem % numCellsX;

            int i = Head[cellIndex];
            while (i != -1) {
                for (auto& offset : NBS_mask) {
                    int nx = (cx + offset[0] + numCellsX) % numCellsX;
                    int ny = (cy + offset[1] + numCellsY) % numCellsY;
                    int nz = (cz + offset[2] + numCellsZ) % numCellsZ;
                    int neighborIndex = nx + numCellsX * (ny + numCellsY * nz);
                    int j = Head[neighborIndex];

                    while (j != -1) {
                        if (i < j) {
                            computeParticleParticleForces(p, i, j, k, gam, domain);
                        }
                        j = Next[j];
                    }
                }
                i = Next[i];
            }
        }

        // Second half-step velocity update
#pragma omp parallel for
        for (int i = 0; i < numParticles; i++) {
            for (int d = 0; d < 3; d++)
                p[i].v[d] += (p[i].f[d] / p[i].m) * (0.5 * dt);
        }

        // Save data periodically
        if (stepCount % saveCount == 0) {
            std::cout << "Current time: " << t << std::endl;
            double totalKE = computeTotalKineticEnergy(p);
            energyFile << std::fixed << std::setprecision(8) << t
                << ","
                << std::fixed << std::setprecision(16) << totalKE
                << "\n";
            double rescaled_t = t / 100;
            std::string csvFilename = "particle_data_" + std::to_string(rescaled_t) + ".csv";
            //outputCSVForParaview(csvFilename, p, t);
            writeParticlesInParallel(csvFilename, p, t);
        }
    }

    energyFile.close();
}

// The main FC3D function with OpenMP
int main() {
    // Check if OpenMP is enabled
#ifdef _OPENMP
    std::cout << "OpenMP is enabled." << std::endl;
#else
    std::cout << "OpenMP is not enabled." << std::endl;
#endif

    // Create a parallel region just to print and check thread info
#pragma omp parallel
    {
#pragma omp single
        {
            int totalThreads = omp_get_num_threads();
            std::cout << "Number of threads: " << totalThreads << "\n";
        }

        int threadID = omp_get_thread_num();
        std::cout << "Hello from thread " << threadID << std::endl;
    }

    int N = 1000000;
    std::vector<double> domainSize = { 0.0, 0.0, 0.0, 0.511776, 0.511776, 0.511776};
    double dt = 4.0787e-6;
    int saveCount = 10000;
    double tMax = 15.0;
    double dissipationSwitchTime = 0.025 * tMax;
    double initialDissipation = 0.0;
    double finalDissipation = 0.5;
    double density = 10000; // kg/m^3
    double stiffness = 1e1;
    double radius = 0.002;
    std::vector<double> gravity = { 0.0,0.0,0.0 };

    // Optional (Already set via the bash script): Set number of threads 
    omp_set_num_threads(10);

    std::vector<Particle> p = initializeParticles3D(N, radius, domainSize, density);
    adjustCoMVelocity3D(p);

    auto start = std::chrono::high_resolution_clock::now();
    DPM3D("FC3D_dpm_simulation_demo", domainSize, saveCount, dt, tMax, stiffness,
        initialDissipation, finalDissipation, gravity, p, dissipationSwitchTime);
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;

    std::cout << "FC3D_dpm_simulation_demo execution time: " << elapsed.count() << " seconds.\n";
    return 0;
}
