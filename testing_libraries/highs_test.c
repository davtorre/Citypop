#include<stdio.h>
#include<stdlib.h>
#include "highs_c_api.h"

// Minimize x + y
// s.t. x + 2y >= 4; 3x + y >= 6 

int main(int argc, char *argv[]) {
    int num_rows = 2; // each row is a constraint
    int num_cols = 2; // each column is a variable
    
    double col_cost[2] = {1.0, 1.0}; // coefficients of x + y
    double col_lower[2] = {0.0, 0.0}; // lower bounds
    double col_upper[2] = {1e30, 1e30}; // upper bounds - 1e30 is HiGHS' infty

    double row_lower[2];
    double row_upper[2];
    row_lower[0] = 4.0; row_lower[1] = 6.0; // lower bound of the two constraints, 4 and 6
    row_upper[0] = 1e30; row_upper[1] = 1e30; // upper bound of the two constraints, infty for both

    int a_start[3] = {0, 2, 4};              // at which index each column starts, think of the fence position
    int a_index[4]    = {0,   1,   0,   1  };
    double a_value[4] = {1.0, 3.0, 2.0, 1.0};
    //                    |    |    |    |
    //                  col0 col0 col1 col1
    //                  row0 row1 row0 row1    
    // HiGHS optimizer
    void *highs = Highs_create();

    Highs_passLp(
            highs,
            num_cols,
            num_rows,
            4,               // non-zero
            kHighsMatrixFormatColwise,
            kHighsObjSenseMinimize,
            0.0,            // objective offset
            col_cost,
            col_lower,
            col_upper,
            row_lower,
            row_upper,
            a_start,
            a_index,
            a_value
            );

    Highs_run(highs);
    int model_status = Highs_getModelStatus(highs);
    
    if (model_status == kHighsModelStatusOptimal) {
        double col_value[2];
        Highs_getSolution(highs, col_value, NULL, NULL, NULL);
        double obj_value = Highs_getObjectiveValue(highs);

        printf("Optimal solution found!\n");
        printf("\tx = %f\n", col_value[0]);
        printf("\ty = %f\n", col_value[1]);
        printf("\tObjective value = %f\n", obj_value);
    } else {
        printf("No solution found. Status = %d\n", model_status);
    }
    
    Highs_destroy(highs);
    return 0;
}


