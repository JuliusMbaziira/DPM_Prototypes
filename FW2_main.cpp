/************************************************************************************
*
* @file    main.cpp
* @author  Julius Mbaziira <j.mbaziira@gmail.com>
* @brief   Model for the educational 2-D Discrete Particle Method (DPM) demonstrator.
*
************************************************************************************/
//-----------------------------------------------------------------------------------
/**************************************************************************************
* FREE-COOLING GRANULAR GAS — SIMULATION OVERVIEW
*
* Physical picture
* ----------------
*   - A dilute assembly of identical discs (2-D analogue of spheres) moves inside a box.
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
*       d  : disc diameter            ( = 2 * radius )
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

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <random>
#include <cmath>
#include <string>
#include "DPM.h"  //This includes the definitions of Particle, Wall, and DPM solver

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif


/*-----------------------------------------------------------------------------
  adjustCoMVelocity
  -----------------
  Zeroes the centre-of-mass velocity so that total linear momentum = 0.

  Input / Output
  --------------
  particles : std::vector<Particle>&
      On exit, each p.v is shifted by  –V_cm  where
          V_cm = sum_i (m_i * v_i) / sum_i m_i
 -----------------------------------------------------------------------------*/
void adjustCoMVelocity(std::vector<Particle>& particles) {
    Vec2D momentum;
    double totalMass = 0.0;

    // Calculate total momentum and mass
    for (const auto& p : particles) {
        momentum[0] += p.v[0] * p.m;
        momentum[1] += p.v[1] * p.m;
        totalMass += p.m;
    }

    // Calculate the CoM velocity
    Vec2D comVelocity;
    if (totalMass != 0.0) {
        comVelocity[0] = momentum[0] / totalMass;
        comVelocity[1] = momentum[1] / totalMass;
    }

    // Subtract the CoM velocity from each particle's velocity
    for (auto& p : particles) {
        p.v[0] -= comVelocity[0];
        p.v[1] -= comVelocity[1];
    }
}

/*-----------------------------------------------------------------------------
  readInitialPositions / readInitialVelocities
  -------------------------------------------
  Load simple two-column text files:

      x  y
      vx vy

  Overwrite the .r or .v fields of the pre-allocated particle array.

  Returns the same vector (convenience for chaining).
 -----------------------------------------------------------------------------*/
std::vector<Particle> readInitialPositions(const std::string& filename, std::vector<Particle>& particles) {
    std::ifstream file(filename);
    std::string line;
    size_t index = 0;

    //while (std::getline(file, line)) {
    while (std::getline(file, line) && index < particles.size()) {
        std::istringstream iss(line);
        double x, y;
        if (iss >> x >> y) {
            particles[index].r = {x, y};
            index++;
        }
    }

    return particles;
}

std::vector<Particle> readInitialVelocities(const std::string& filename, std::vector<Particle>& particles) {
    std::ifstream file(filename);
    std::string line;
    size_t index = 0;

    while (std::getline(file, line) && index < particles.size()) {
        std::istringstream iss(line);
        double vx, vy;
        if (iss >> vx >> vy) {
            particles[index].v = { vx, vy };
            index++;
        }
    }

    return particles;
}


/*-----------------------------------------------------------------------------
  initializeParticles
  -------------------
  - Places N discs on a square lattice inside domainSize.
  - Assigns random velocities from a uniform box (scaled by 0.2).
  - Mass = rho * pi * R^2.
  - Calls adjustCoMVelocity so total momentum is zero.
 -----------------------------------------------------------------------------*/
std::vector<Particle> initializeParticles(int N, double radius, const std::array<double, 4>& domainSize, double density) {
    std::vector<Particle> particles;
    particles.reserve(N);

    double particleVolume = M_PI * radius * radius;  // Area in 2D is used as 'volume'
    double particleMass = density * particleVolume;

    int N1 = std::ceil(std::sqrt(N));  // Calculate number of particles per row and column
    double dx = (domainSize[2] - domainSize[0]) / (N1 + 1);
    double dy = (domainSize[3] - domainSize[1]) / (N1 + 1);

    std::default_random_engine generator;
    std::uniform_real_distribution<double> distribution(-1.0, 1.0);  // Uniform distribution for random velocities

    for (int ix = 1; ix <= N1; ++ix) {
        for (int iy = 1; iy <= N1; ++iy) {
            if (particles.size() >= N) break;
            //double x = domainSize[0] + ix * dx;
            //double y = domainSize[1] + iy * dy;
            //double vx = -0.2 * distribution(generator);  // Scale and center the distribution
            //double vy = 0.2 * distribution(generator);

            //Particle particle = { radius, particleMass, {x, y}, {vx, vy}, {0, 0} };  // Radius, Mass, Position, Velocity, Force
            Particle particle = { radius, particleMass, {0, 0}, {0, 0}, {0, 0} };  // Radius, Mass, Position, Velocity, Force
            particles.push_back(particle);
        }
    }

    std::string posFile = "InitialPositions.txt.txt";
    std::string velFile = "InitialVelocities.txt.txt";

    particles = readInitialPositions(posFile, particles);
    particles = readInitialVelocities(velFile, particles);

    // Adjust the velocities so that the center of mass velocity is zero
    adjustCoMVelocity(particles);

    // Just for demonstration: print out the loaded data
    /*for (const auto& p : particles) {
        std::cout << "Position: (" << p.r[0] << ", " << p.r[1] << ")"
            << " Velocity: (" << p.v[0] << ", " << p.v[1] << ")" << std::endl;
    }*/

    return particles;
}

/*-----------------------------------------------------------------------------
  defineWalls
  -----------
  Build four axis-aligned walls from domainSize:
      left, right, bottom, top.
  Normals point toward +x or +y so they push particles back inside.
 -----------------------------------------------------------------------------*/
std::vector<Wall> defineWalls(const std::array<double, 4>& domainSize) {
    std::vector<Wall> walls;

    // Define walls based on domain size: [xmin, ymin, xmax, ymax]
    walls.push_back({ { -1,  0 }, {domainSize[0], 0} });  // Left wall
    walls.push_back({ {  1,  0 }, {domainSize[2], 0} });  // Right wall
    walls.push_back({ {  0, -1 }, {0, domainSize[1]} });  // Bottom wall
    walls.push_back({ {  0,  1 }, {0, domainSize[3]} });  // Top wall

    return walls;
}

/*-----------------------------------------------------------------------------
  main
  ----
  1.  Create DPM solver instance and set global parameters.
  2.  Initialise particles and walls.
  3.  Call solve() – this runs until tMax and writes diagnostics.
 -----------------------------------------------------------------------------*/
int main() {
    // Define an instance of the DPM solver for the freeCooling model
    DPM FC2D_ON2_simulation;
    FC2D_ON2_simulation.dt = 5e-5;

    // Set global parameters
    FC2D_ON2_simulation.k = 1000;
    FC2D_ON2_simulation.initialDissipation = 0.0;
    FC2D_ON2_simulation.finalDissipation = 0.25;
    
   
    FC2D_ON2_simulation.tMax = 1.0;
    //FC2D_ON2_simulation.tMax = 10.0;
    FC2D_ON2_simulation.gravity = { 0, 0 };
    FC2D_ON2_simulation.saveCount = 1000;

    int N = 200;  // Number of particles
    double radius = 0.0002;
    double density = 10000;
    //std::array<double, 4> domainSize = { 0, 0, 0.010, 0.010 };  // xmin, ymin, xmax, ymax
    FC2D_ON2_simulation.domainSize = { 0, 0, 0.010, 0.010 };  // xmin, ymin, xmax, ymax

    FC2D_ON2_simulation.particles = initializeParticles(N, radius, FC2D_ON2_simulation.domainSize, density);
    FC2D_ON2_simulation.walls = defineWalls(FC2D_ON2_simulation.domainSize);

    FC2D_ON2_simulation.solve();

    return 0;
}