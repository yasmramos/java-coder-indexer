package com.yasmramos.service;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Nested;

import static org.junit.jupiter.api.Assertions.*;
import static org.assertj.core.api.Assertions.*;

/**
 * Unit tests for CalculatorService.
 */
@DisplayName("CalculatorService Tests")
class CalculatorServiceTest {

    private CalculatorService calculator;

    @BeforeEach
    void setUp() {
        calculator = new CalculatorService();
    }

    @Nested
    @DisplayName("Addition Tests")
    class AdditionTests {

        @Test
        @DisplayName("Should add two positive numbers")
        void shouldAddTwoPositiveNumbers() {
            int result = calculator.add(5, 3);
            assertEquals(8, result);
        }

        @Test
        @DisplayName("Should add two negative numbers")
        void shouldAddTwoNegativeNumbers() {
            int result = calculator.add(-5, -3);
            assertEquals(-8, result);
        }

        @Test
        @DisplayName("Should add positive and negative numbers")
        void shouldAddPositiveAndNegativeNumbers() {
            int result = calculator.add(5, -3);
            assertEquals(2, result);
        }

        @Test
        @DisplayName("Should add with zero")
        void shouldAddWithZero() {
            int result = calculator.add(5, 0);
            assertEquals(5, result);
        }
    }

    @Nested
    @DisplayName("Subtraction Tests")
    class SubtractionTests {

        @Test
        @DisplayName("Should subtract two positive numbers")
        void shouldSubtractTwoPositiveNumbers() {
            int result = calculator.subtract(10, 4);
            assertEquals(6, result);
        }

        @Test
        @DisplayName("Should subtract negative numbers")
        void shouldSubtractNegativeNumbers() {
            int result = calculator.subtract(-5, -3);
            assertEquals(-2, result);
        }

        @Test
        @DisplayName("Should subtract from zero")
        void shouldSubtractFromZero() {
            int result = calculator.subtract(0, 5);
            assertEquals(-5, result);
        }
    }

    @Nested
    @DisplayName("Multiplication Tests")
    class MultiplicationTests {

        @Test
        @DisplayName("Should multiply two positive numbers")
        void shouldMultiplyTwoPositiveNumbers() {
            int result = calculator.multiply(4, 5);
            assertEquals(20, result);
        }

        @Test
        @DisplayName("Should multiply by zero")
        void shouldMultiplyByZero() {
            int result = calculator.multiply(5, 0);
            assertEquals(0, result);
        }

        @Test
        @DisplayName("Should multiply negative numbers")
        void shouldMultiplyNegativeNumbers() {
            int result = calculator.multiply(-3, -4);
            assertEquals(12, result);
        }

        @Test
        @DisplayName("Should multiply positive and negative numbers")
        void shouldMultiplyPositiveAndNegativeNumbers() {
            int result = calculator.multiply(3, -4);
            assertEquals(-12, result);
        }
    }

    @Nested
    @DisplayName("Division Tests")
    class DivisionTests {

        @Test
        @DisplayName("Should divide two positive numbers")
        void shouldDivideTwoPositiveNumbers() {
            double result = calculator.divide(10, 2);
            assertEquals(5.0, result);
        }

        @Test
        @DisplayName("Should divide with decimal result")
        void shouldDivideWithDecimalResult() {
            double result = calculator.divide(7, 2);
            assertEquals(3.5, result);
        }

        @Test
        @DisplayName("Should throw exception when dividing by zero")
        void shouldThrowExceptionWhenDividingByZero() {
            assertThatThrownBy(() -> calculator.divide(5, 0))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessage("Division by zero is not allowed");
        }

        @Test
        @DisplayName("Should divide negative numbers")
        void shouldDivideNegativeNumbers() {
            double result = calculator.divide(-10, 2);
            assertEquals(-5.0, result);
        }
    }

    @Nested
    @DisplayName("Power Tests")
    class PowerTests {

        @Test
        @DisplayName("Should calculate power with positive exponent")
        void shouldCalculatePowerWithPositiveExponent() {
            int result = calculator.power(2, 3);
            assertEquals(8, result);
        }

        @Test
        @DisplayName("Should return 1 when exponent is zero")
        void shouldReturnOneWhenExponentIsZero() {
            int result = calculator.power(5, 0);
            assertEquals(1, result);
        }

        @Test
        @DisplayName("Should return base when exponent is one")
        void shouldReturnBaseWhenExponentIsOne() {
            int result = calculator.power(5, 1);
            assertEquals(5, result);
        }

        @Test
        @DisplayName("Should throw exception when exponent is negative")
        void shouldThrowExceptionWhenExponentIsNegative() {
            assertThatThrownBy(() -> calculator.power(2, -1))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessage("Exponent must be non-negative");
        }

        @Test
        @DisplayName("Should calculate power of zero")
        void shouldCalculatePowerOfZero() {
            int result = calculator.power(0, 5);
            assertEquals(0, result);
        }
    }

    @Nested
    @DisplayName("Even Number Tests")
    class EvenNumberTests {

        @Test
        @DisplayName("Should return true for even number")
        void shouldReturnTrueForEvenNumber() {
            assertTrue(calculator.isEven(4));
        }

        @Test
        @DisplayName("Should return false for odd number")
        void shouldReturnFalseForOddNumber() {
            assertFalse(calculator.isEven(3));
        }

        @Test
        @DisplayName("Should return true for zero")
        void shouldReturnTrueForZero() {
            assertTrue(calculator.isEven(0));
        }

        @Test
        @DisplayName("Should handle negative even numbers")
        void shouldHandleNegativeEvenNumbers() {
            assertTrue(calculator.isEven(-4));
        }

        @Test
        @DisplayName("Should handle negative odd numbers")
        void shouldHandleNegativeOddNumbers() {
            assertFalse(calculator.isEven(-3));
        }
    }

    @Nested
    @DisplayName("Factorial Tests")
    class FactorialTests {

        @Test
        @DisplayName("Should calculate factorial of zero")
        void shouldCalculateFactorialOfZero() {
            long result = calculator.factorial(0);
            assertEquals(1, result);
        }

        @Test
        @DisplayName("Should calculate factorial of one")
        void shouldCalculateFactorialOfOne() {
            long result = calculator.factorial(1);
            assertEquals(1, result);
        }

        @Test
        @DisplayName("Should calculate factorial of positive number")
        void shouldCalculateFactorialOfPositiveNumber() {
            long result = calculator.factorial(5);
            assertEquals(120, result);
        }

        @Test
        @DisplayName("Should calculate factorial of larger number")
        void shouldCalculateFactorialOfLargerNumber() {
            long result = calculator.factorial(10);
            assertEquals(3628800, result);
        }

        @Test
        @DisplayName("Should throw exception for negative number")
        void shouldThrowExceptionForNegativeNumber() {
            assertThatThrownBy(() -> calculator.factorial(-1))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessage("Factorial is not defined for negative numbers");
        }
    }
}
