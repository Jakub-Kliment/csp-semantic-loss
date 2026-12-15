package minicpbp.examples;

import minicpbp.engine.core.IntVar;
import minicpbp.engine.core.Solver;
import static minicpbp.cp.Factory.*;
import py4j.GatewayServer;
import java.util.Map;
import java.util.stream.IntStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.DoubleBuffer;

public class SudokuLossServer {

    public SudokuLossServer() {}

    /**
     * One solver per thread: 81 cells with domain 0..8 and 27 AllDifferent constraints (rows, columns, boxes).
     */
    private class SolverInstance {
        Solver cp;
        IntVar[] vars;

        SolverInstance() {
            cp = makeSolver();
            vars = makeIntVarArray(cp, 81, 9);
            for (int i = 0; i < 81; i++) vars[i].setName("v" + i);
            for (int i = 0; i < 9; i++) {
                IntVar[] row = new IntVar[9], col = new IntVar[9], box = new IntVar[9];
                for (int j = 0; j < 9; j++) {
                    row[j] = vars[i * 9 + j];
                    col[j] = vars[j * 9 + i];
                    box[j] = vars[(i / 3 * 3 + j / 3) * 9 + (i % 3 * 3 + j % 3)];
                }
                cp.post(allDifferent(row));
                cp.post(allDifferent(col));
                cp.post(allDifferent(box));
            }
        }
    }

    private final ThreadLocal<SolverInstance> threadSolver = ThreadLocal.withInitial(SolverInstance::new);

    /**
     * Input: B x 81 x 9 marginals as little-endian doubles. Output: for each instance, the loss followed by
     * its 81 x 9 gradients. Raw bytes avoid Py4J converting every number separately.
     */
    public byte[] computeBatch(byte[] flatMarginalsBytes) {
        DoubleBuffer inDb = ByteBuffer.wrap(flatMarginalsBytes).order(ByteOrder.LITTLE_ENDIAN).asDoubleBuffer();
        
        int instanceSize = 81 * 9;
        int batchSize = inDb.capacity() / instanceSize;
        int resultSizePerInstance = 1 + 81 * 9;
        double[] allResults = new double[batchSize * resultSizePerInstance];

        IntStream.range(0, batchSize).parallel().forEach(b -> {
            SolverInstance si = threadSolver.get();
            int offset = b * instanceSize;
            for (int i = 0; i < 81; i++) {
                si.vars[i].resetMarginals();
                for (int v = 0; v < 9; v++) {
                    si.vars[i].setMarginal(v, inDb.get(offset + i * 9 + v));
                }
            }

            int resOffset = b * resultSizePerInstance;
            allResults[resOffset] = si.cp.globalLossFct();
            
            Map<IntVar, double[]> gradMap = si.cp.globalGradients();
            for (int i = 0; i < 81; i++) {
                double[] vGrads = gradMap.get(si.vars[i]);
                if (vGrads != null) {
                    System.arraycopy(vGrads, 0, allResults, resOffset + 1 + i * 9, 9);
                }
            }
        });

        ByteBuffer outBb = ByteBuffer.allocate(allResults.length * 8).order(ByteOrder.LITTLE_ENDIAN);
        outBb.asDoubleBuffer().put(allResults);
        return outBb.array();
    }

    public static void main(String[] args) {
        int port = 25333;
        if (args.length > 0) {
            port = Integer.parseInt(args[0]);
        }
        new GatewayServer(new SudokuLossServer(), port).start();
        System.out.println("Sudoku Loss Server Started (Port " + port + ").");
    }
}
